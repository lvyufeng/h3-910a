"""B01 admission/transport contracts only. No torch, ACL or backend is imported."""
from __future__ import annotations

import ctypes
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

if __package__:
    from . import run_qkv_slab as b, ts58_host_audit as audit
else:
    import run_qkv_slab as b
    import ts58_host_audit as audit


class Gates(unittest.TestCase):
    def test_fresh_handoff_cannot_cross_run_or_source_set(self):
        stamp = datetime(2026,12,7,13,tzinfo=timezone.utc)
        pins = {name: 'a'*64 for name in b.SOURCES}
        boot = '12345678-1234-1234-1234-123456789abc'
        v = {'scope':b.SCOPE,'run_id':b.RUN_ID,'project_in_progress_verified':True,
             'start_comment':'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-1234',
             'lease':{'host':'ts-58','pool':'dormant','note':'#30:'+b.RUN_ID,
                      'claimed_at':stamp.isoformat(),'expires_at':(stamp+timedelta(minutes=40)).isoformat()},
             'clock':{'target_boot_id':boot,'target_boottime_ns':50,'controller_verified_at':stamp.isoformat()},
             'sources':pins,'bridge_sha256':b.common.BRIDGE_SHA,'cann_env_sha256':b.CANN_SHA}
        def call(value, **kw):
            return b.handoff(value, **({'boot_id':boot,'now_ns':2_000_000_050,'source_hashes':pins}|kw))
        self.assertEqual(call(v)['lease_remaining_lower_bound_ns'],2398*10**9)
        for key, val in [('scope',b.common.SCOPE),('run_id',b.common.RUN_ID)]:
            with self.assertRaisesRegex(b.common.Stop,'wrong_scope_or_project'):
                call(v|{key:val})
        bad=deepcopy(v); bad['lease']['note']='#30:'+b.common.RUN_ID
        with self.assertRaisesRegex(b.common.Stop,'wrong_lease'): call(bad)
        with self.assertRaisesRegex(b.common.Stop,'source_pin_mismatch'): call(v,source_hashes={})
        with self.assertRaisesRegex(b.common.Stop,'expired_or_future_handoff'): call(v,now_ns=91*10**9+50)

    def test_metadata_24_is_an_exact_integer_not_a_micro_compatibility_list(self):
        name=b.slab.KERNEL; obj=b'unit test bytes, no ELF'; meta=dict(binFileName=name,binFileSuffix='.o',kernelName=name+'__kernel0',
            coreType='AiCore',blockDim=24,magic='RT_DEV_BINARY_MAGIC_ELF',opParaSize=0,sha256=b.common.digest(obj),parameters=[None]*5)
        self.assertEqual(b.common.exact_kernel_metadata(obj,meta,name,block_dim=24),name+'__kernel0')
        with self.assertRaises(b.common.Stop): b.common.prove_metadata(obj,meta,name)
        for wrong in (True,1,24.0,23,25,'24'):
            with self.assertRaises(b.common.Stop): b.common.exact_kernel_metadata(obj,meta|{'blockDim':wrong},name,block_dim=24)

    def test_physical_budget_and_static_scratch_both_checked(self):
        class Count:
            count=24
            def __call__(self,device,attr,ptr):
                assert device==0 and attr==101
                ctypes.cast(ptr,ctypes.POINTER(ctypes.c_int64)).contents.value=self.count
                return 0
        count=Count(); lib=NS(aclrtGetDeviceInfo=count)
        limits=dict(CORE_NUM=32,L1_SIZE=430080,L0C_SIZE=4096,UB_SIZE=4096); plat=NS(get_soc_spec=limits.__getitem__)
        self.assertEqual(b.capacity(plat,lib)['block_dim'],24)
        count.count=23
        with self.assertRaisesRegex(b.common.Stop,'physical_aicores'): b.capacity(plat,lib)
        count.count=24
        for k in limits:
            smaller=limits|{k:23 if k=='CORE_NUM' else limits[k]-1}
            with self.assertRaisesRegex(b.common.Stop,'onchip_memory'):
                b.capacity(NS(get_soc_spec=smaller.__getitem__),lib)

    def test_safe_summary_retains_qkv_gate_and_redacts_undeclared_data(self):
        pins={p:'d'*64 for p in b.SOURCES}
        row={'shape_mkn':[16,5376,21504],'block_dim':24,'compiler_core_count':32,'core_count':30,
             'kernel_symbol':b.slab.KERNEL+'__kernel0','l1_bytes':1048576,'ub_bytes':262144,'l0c_bytes':262144,
             'fixture_prepare_wall_s':1.5,'launches':[{'first_mismatch_mn':[15,21503],'witness_positive_i32':86709377}]}
        msg={'sources':pins, 'trials':[row]}; self.assertEqual(audit.project_object(msg|{'raw_log':'private'}),msg)
        self.assertEqual(audit.project_object({'kernel_symbol':'unknown','first_mismatch_mn':[16,0]}),{})

    def test_describe_or_wrong_machine_never_imports_torch(self):
        cmd=[sys.executable,'-B','-S',b.__file__]; d=subprocess.run(cmd+['--describe'],capture_output=True,check=True,timeout=5)
        obj=json.loads(d.stdout); self.assertEqual(obj['run_id'],b.RUN_ID); self.assertTrue(obj['not_executed']); self.assertFalse(obj['weights_loaded'])
        if os.uname().nodename!='ascend58':
            d=subprocess.run(cmd+['--diagnostic-only'],capture_output=True,timeout=5)
            self.assertNotEqual(d.returncode,0); self.assertIn(b'wrong_host',d.stderr); self.assertNotIn(b'ModuleNotFoundError',d.stderr)


class MultiChain(unittest.TestCase):
    HEAD = "k.o: file format elf64-hiipu\nDisassembly of section .text:\n"
    OPS = {"M": "MMAD.s8", "W": "MOV_L0C32_TO_UB", "D": "MOV_UB_TO_OUT"}

    def fixture(self, sequence):
        words = [0x01020304 + i for i in range(len(sequence))]
        body = "".join(f"{4*i:08x}:    {w:08x}   {self.OPS[token]} x0 x1\n"
                       for i, (token, w) in enumerate(zip(sequence, words)))
        obj = b"".join(struct.pack("<I", w) for w in words)
        return self.HEAD + body, b.common.KernelSpan(0, 0, len(obj)), obj

    def test_each_panel_keeps_its_own_cube_writeback_chain(self):
        for sequence in ("MWD", "MMWD", "MMWDD", "MWDMMWD", "MWDMWDMMMWD"):
            with self.subTest(sequence=sequence):
                text, span, obj = self.fixture(sequence)
                got = b.common.instruction_evidence(text, span, obj, single_group=False)
                self.assertEqual((got["mmad_instruction_lines"], got["writeback_instruction_lines"],
                                  got["ub_to_gm_instruction_lines"]), (sequence.count("M"), sequence.count("W"), sequence.count("D")))
                self.assertEqual(got["isa_chain_groups"], len(re.findall(r"M+W+D+", sequence)))
        strict, span, obj = self.fixture("MWDMMWD")
        with self.assertRaisesRegex(b.common.Stop, "signed_cube_or_complete_writeback_not_proven"):
            b.common.instruction_evidence(strict, span, obj)

    def test_reordered_missing_or_foreign_cube_operations_refuse(self):
        for sequence in ("MWM", "WD", "MD", "MW", "WMD", "MWDM", "MWMWD"):
            with self.subTest(sequence=sequence):
                text, span, obj = self.fixture(sequence)
                with self.assertRaisesRegex(b.common.Stop, "signed_cube_or_complete_writeback_not_proven"):
                    b.common.instruction_evidence(text, span, obj, single_group=False)
        for bad in ("MMAD.f16", "MMAD", "MOV_L0C8_TO_UB", "MOV_UB_TO_OUTSIDE"):
            text, span, obj = self.fixture("MWD")
            op = {"MMAD.f16": "MMAD.f16", "MMAD": "MMAD", "MOV_L0C8_TO_UB": "MOV_L0C8_TO_UB",
                  "MOV_UB_TO_OUTSIDE": "MOV_UB_TO_OUTSIDE"}[bad]
            altered = text.replace("MMAD.s8", op) if bad.startswith("MMAD") else text.replace("MOV_L0C32_TO_UB", op) if bad.startswith("MOV_L0C8") else text.replace("MOV_UB_TO_OUT", op)
            with self.assertRaises(b.common.Stop):
                b.common.instruction_evidence(altered, span, obj, single_group=False)

    def test_word_must_match_the_elf_and_span_bounds_are_enforced(self):
        text, span, obj = self.fixture("MWD")
        with self.assertRaisesRegex(b.common.Stop, "decoded_word_does_not_match_elf"):
            b.common.instruction_evidence(text.replace("01020304", "00000000"), span, obj, single_group=False)
        # A writeback outside the proven .text span must not complete a chain.
        partial, span, obj = self.fixture("MW")
        outside = partial + "00000020:    0a0b0c0d   MOV_UB_TO_OUT x0 x1\n"
        with self.assertRaisesRegex(b.common.Stop, "signed_cube_or_complete_writeback_not_proven"):
            b.common.instruction_evidence(outside, span, obj, single_group=False)


class IsaFamilies(unittest.TestCase):
    HEAD = "k.o: file format elf64-hiipu\nDisassembly of section .text:\n"

    def fixture(self, ops):
        words = [0x01020304 + i for i in range(len(ops))]
        body = "".join(f"{4*i:08x}:    {w:08x}   {op} x0 x1\n" for i, (op, w) in enumerate(zip(ops, words)))
        return self.HEAD + body, b.common.KernelSpan(0, 0, 4*len(words)), b"".join(struct.pack("<I", w) for w in words)

    def test_family_variants_and_histogram_are_recorded(self):
        for wb, dma in (("MOV_L0C32_TO_UB", "MOV_UB_TO_OUT"), ("MOV_L0C8_TO_UB", "MOV_UBUF_TO_GM"),
                        ("MOV_L0C32_TO_UBUF", "MOV_UB_TO_OUT")):
            ops = ["MMAD.s8", "MMAD.s8", wb, wb, dma]
            text, span, obj = self.fixture(ops)
            got = b.common.isa_chain_evidence(text, span, obj)
            self.assertEqual((got["mmad_instruction_lines"], got["writeback_instruction_lines"],
                              got["ub_to_gm_instruction_lines"]), (2, 2, 1))
            self.assertTrue(got["isa_chain_ordered"])
            self.assertEqual(got["isa_token_pattern"], "MMWWD")
            hist = dict(item.split(":") for item in got["isa_opcode_histogram"].split(";"))
            self.assertEqual(hist["MMAD.S8"], "2")
            self.assertEqual(hist[wb.upper()], "2")
            self.assertEqual(got["elf_kernel_text_bytes"], 20)

    def test_structural_requirements_stay_fail_closed(self):
        for ops in (["MMAD.f16", "MOV_L0C32_TO_UB", "MOV_UB_TO_OUT"],
                    ["MOV_L0C32_TO_UB", "MOV_UB_TO_OUT"],
                    ["MMAD.s8", "MOV_UB_TO_OUT"], ["MMAD.s8", "MOV_L0C32_TO_UB"],
                    ["MMAD.s8", "MOV_L0C32_TO_UB", "MOV_OUT_TO_L1"]):
            with self.subTest(ops=ops):
                text, span, obj = self.fixture(ops)
                with self.assertRaisesRegex(b.common.Stop, "signed_cube_or_complete_writeback_not_proven"):
                    b.common.isa_chain_evidence(text, span, obj)

    def test_ordering_is_reported_not_assumed(self):
        text, span, obj = self.fixture(["MMAD.s8", "MOV_L0C32_TO_UB", "MOV_UB_TO_OUT", "MMAD.s8"])
        got = b.common.isa_chain_evidence(text, span, obj)
        self.assertFalse(got["isa_chain_ordered"]); self.assertEqual(got["isa_chain_groups"], 1)
        interleaved, span, obj = self.fixture(["MMAD.s8", "MOV_L0C32_TO_UB", "MMAD.s8", "MOV_L0C32_TO_UB",
                                               "MOV_UB_TO_OUT", "MOV_UB_TO_OUT"])
        got = b.common.isa_chain_evidence(interleaved, span, obj)
        self.assertFalse(got["isa_chain_ordered"]); self.assertEqual(got["isa_chain_groups"], 1)


class Flow(unittest.TestCase):
    def exercise(self, fault):
        # Record ordering with ordinary bytes. The fake bridge returns a fixed
        # independently characterized blocked fixture, never computes device results.
        sent=[]; traces=[]; row={'launches':[]}; logical=b.fx.expected_mn(); data=bytearray(b.Y_BYTES)
        for start in range(0,21504,16):
            for m in range(16):
                at=(start*16+m*16)*4; ix=(m*21504+start)*4
                data[at:at+64]=logical[ix:ix+64]
        class Tensor:
            def __init__(self,raw=b''): self.raw=raw
            def reshape(self,_): return self
            def to(self,_): return self
            def copy_(self,src): self.raw=src.raw
            def data_ptr(self): return id(self)
        out=Tensor(); memlog=[]
        npu=NS(reset_peak_memory_stats=lambda d:None,synchronize=lambda:None,current_stream=lambda:NS(npu_stream=12),
               current_device=lambda:0,max_memory_allocated=lambda d:117000000,max_memory_reserved=lambda d:150000000)
        torch=NS(npu=npu,device=lambda k,i:'privateuseone:0',int8=0,int32=1,frombuffer=lambda v,dtype:Tensor(bytes(v)),
                 empty=lambda *a,**k:out,full=lambda shape,mark,**kw:Tensor(struct.pack('<i',mark)*344064))
        def launch(handle,symbol,grid,*args):
            self.assertEqual((handle,symbol,grid,len(args)),(1,b'kernel',24,6)); sent.append(grid)
            if fault=='sync': return 0
            out.raw=bytes(data); return 0
        def readback(_,tensor):
            if tensor is not out and fault=='operand': return b'bad'
            if tensor is out:
                memlog.append(tensor.raw[:4]);
                if fault=='sentinel' and len(sent)==1 and len(memlog)==3: return bytes(b.Y_BYTES)
            return tensor.raw
        lib=NS(fa910a_register=lambda *args:1, fa910a_launch=launch, fa910a_sync=lambda _:1 if fault=='sync' else 0)
        with patch.object(b,'synthetic_operands',return_value=(bytearray([1]),bytearray([2]),bytearray([3]),bytearray([4]))), \
             patch.object(b,'capacity',return_value={'core_count':30}), patch.object(b,'host_bytes',side_effect=readback), \
             patch.object(b.common,'exact_gm_operands',return_value=[]), patch.object(b,'build',return_value=nullcontext(('/proc/self/fd/999','kernel'))):
            if fault:
                with self.assertRaises(b.common.Stop) as error: b.run_case(torch,None,None,None,None,lib,row)
                self.assertIn({'sync':'sync_failed','operand':'operand_roundtrip','sentinel':'sentinel_missing'}[fault],str(error.exception))
            else:
                b.run_case(torch,None,None,None,None,lib,row)
                self.assertTrue(row['input_prelaunch_exact'] and row['operands_unchanged'] and row['repeat_i32_words_identical'])
                self.assertEqual([l['words'] for l in row['launches']],[344064]*2)
                self.assertEqual([l['sentinel'] for l in row['launches']],[1<<29,-(1<<29)])
                self.assertTrue(all(l['sentinel_prelaunch_exact'] and not l['mismatching_i32_words'] for l in row['launches']))
        return len(sent)

    def test_two_fresh_sentinels_no_replay_after_fault(self):
        for fault,count in ((None,2),('sync',1),('operand',0),('sentinel',1)):
            with self.subTest(fault=fault): self.assertEqual(self.exercise(fault),count)


if __name__=='__main__': unittest.main()
