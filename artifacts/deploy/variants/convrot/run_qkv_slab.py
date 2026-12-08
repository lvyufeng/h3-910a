#!/usr/bin/env python3
"""B05 synthetic QKV entry and shared fixed-shape device transport. No model or service."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time

if __package__:
    from . import run_i8_micro as common, qkv_i8_fixture as fx, qkv_i8_slab as slab
else:
    import run_i8_micro as common
    import qkv_i8_fixture as fx
    import qkv_i8_slab as slab

RUN_ID = 'qkv20261208b05'
SCOPE = 'convrot_ts58_card0_qkv_synthetic_only'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
SOURCES = ('run_convrot_qkv.sh', 'run_qkv_slab.py', 'run_i8_micro.py', 'qkv_i8_fixture.py', 'qkv_i8_slab.py')
CANN_SHA = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
X_MK = '2e45f46a506381a14cad783235fb4ab4d71e6401d82227f5960317a9dae91eff'
X_GM = '836ca7de961e5b993ec2ba878d29060c8efd0535e1a558cf8420b54741695718'
W_NK = 'e38e2277772cad89c91ee4b541fc5d88c81c105321c661559cf09b6f0d34a021'
W_GM = '2dadbee5e2bc43655abd3a9755b17e885c9c9b4bb675b6aa7537fe327ff8a41a'
EXPECTED = '46a965776516bda5917b6d8a7eb938e2d1e5fb7f189f1d555e45a241d61c876b'
SHAPES = ((168,16,32), (336,168,64,32), (32,), (32,), (1344,16,16))
Y_BYTES = 344064 * 4
need = common.require
clock = time.perf_counter


def handoff(value, *, boot_id, now_ns, source_hashes):
    return common.checked_handoff(value, boot_id=boot_id, now_ns=now_ns, source_hashes=source_hashes,
                                  scope=SCOPE, run_id=RUN_ID, sources=SOURCES)


def synthetic_operands():
    dense = fx.activation_mk(); x = slab.pack_activation_i8(dense)
    need(common.digest(dense) == X_MK and common.digest(x) == X_GM, 'qkv_input_fixture_changed')
    w = bytearray(slab.N * slab.K); original = sha256()
    for i in range(slab.PANELS):
        block = fx.dense_weight_panel(i); original.update(block)
        start = i * slab.PANEL_BYTES
        w[start:start+slab.PANEL_BYTES] = slab.pack_weight_panel_i8(block)
    need(original.hexdigest() == W_NK and common.digest(w) == W_GM
         and common.digest(fx.expected_mn()) == EXPECTED, 'qkv_weight_or_reference_changed')
    return x, w, bytearray([17])*32, bytearray([237])*32


def capacity(plat, lib):
    query = lib.aclrtGetDeviceInfo
    query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    query.restype = ctypes.c_int
    actual = ctypes.c_int64(); rc = query(0, 101, ctypes.byref(actual))
    need(rc == 0 and 24 <= actual.value <= 64, 'not_enough_verified_physical_aicores')
    limits = {label: int(plat.get_soc_spec(name)) for name,label in (
        ('CORE_NUM','compiler_core_count'), ('L1_SIZE','l1_bytes'), ('L0C_SIZE','l0c_bytes'), ('UB_SIZE','ub_bytes'))}
    need(limits['compiler_core_count'] >= 24 and limits['l1_bytes'] >= 430080 and
         limits['l0c_bytes'] >= 4096 and limits['ub_bytes'] >= 4096, 'insufficient_sdk_core_or_onchip_memory')
    return dict(core_count=actual.value, block_dim=24, **limits)


@contextmanager
def build(tik, llvm, row):
    work = ROOT / 'build-qkv'; work.mkdir(mode=0o700); row['phase'] = 'qkv_emit_and_build'; start = clock()
    os.chdir(work)
    try:
        instance, name, inputs, outputs = slab.emit_kernel(tik)
        need(name == slab.KERNEL and len(inputs) == 4 and len(outputs) == 1, 'qkv_emitter_changed')
        instance.BuildCCE(kernel_name=name, inputs=list(inputs), outputs=list(outputs),
                          config={'dump_cce_code': False, 'save_temp_cce_file': True})
        row['build_cce_returned'] = True
    finally:
        row['build_wall_s'] = clock()-start; os.chdir(ROOT)
    stem = work / 'kernel_meta' / name
    row['phase'] = 'qkv_metadata'; obj = common.read_generated(stem.with_suffix('.o'), 2<<20, root=ROOT)
    meta = common.read_generated(stem.with_suffix('.json'), 65536, root=ROOT)
    row.update(object_sha256=common.digest(obj), metadata_sha256=common.digest(meta))
    sym = common.exact_kernel_metadata(obj, json.loads(meta), name, block_dim=24)
    row['kernel_symbol'] = sym; span = common.device_kernel_span(obj, sym)
    row['phase'] = 'qkv_cce_and_isa'
    row['generated_signature_cce_sha256'] = common.candidate_cce_hash(work, sym, run_root=ROOT)
    with common.sealed_kernel_object(obj) as (fd, path):
        dump = subprocess.run([str(llvm), '-f','-d','-t',path], cwd=work, pass_fds=(fd,), capture_output=True, timeout=20)
        need(dump.returncode == 0 and 0 < len(dump.stdout) <= 2<<20, 'qkv_disassembly_failed')
        common.write_new(work/'device-disassembly.txt', dump.stdout)
        row['disassembly_sha256'] = common.digest(dump.stdout)
        row.update(common.isa_chain_evidence(dump.stdout.decode('ascii'), span, obj), explicit_five_gm_abi_verified=True)
        yield path, sym


def host_bytes(torch, t):
    cpu = t.detach().to('cpu').reshape(-1)
    need(cpu.device.type == 'cpu' and cpu.dtype == t.dtype and cpu.numel() == t.numel()
         and cpu.is_contiguous() and cpu.element_size() in (1,4), 'readback_dtype_or_layout_changed')
    # One raw typed read, bounded by a previously verified contiguous CPU Tensor.
    # Avoid creating a list of 115 million Python integers during operand audit.
    size = cpu.numel()*cpu.element_size()
    need(0 < size <= 115605504 and cpu.data_ptr() > 0, 'unexpected_readback_extent')
    return ctypes.string_at(cpu.data_ptr(), size)


def register_verified(lib, path, sym, row):
    row['phase'] = 'qkv_register'
    start = clock()
    handle = lib.fa910a_register(os.fsencode(path), sym.encode('ascii'))
    row['registration_wall_s'] = clock() - start
    need(bool(handle), 'qkv_registration_failed')
    row.update(registration_nonnull=True, registered_from_sealed_bytes=True)
    return handle


def compare_synthetic(y):
    result = fx.compare_blocked(y)
    result['witness_positive_i32'], result['witness_negative_i32'] = result.pop('signed_witnesses')
    return result


def measure_registered(torch, torch_npu, lib, handle, sym, raw, compare_output, expected_sha, witness_field, row):
    """Shared fixed-shape DMA, two launches and full readback; no fixture or build selection."""
    hashes=tuple(map(common.digest,raw)); payload=sum(map(len,raw)); dev=torch.device('npu',0)
    torch.npu.reset_peak_memory_stats(0); start=clock()
    operands=tuple(torch.frombuffer(v,dtype=torch.int8).reshape(shape).to(dev) for v,shape in zip(raw,SHAPES[:4],strict=True))
    out=torch.empty(SHAPES[-1],dtype=torch.int32,device=dev); torch.npu.synchronize()
    row.update(staging_h2d_wall_s=clock()-start, staging_h2d_payload_bytes=payload, phase='qkv_gm_audit')
    tensors=(*operands,out)
    row['operands']=common.exact_gm_operands(torch, torch_npu, tensors, SHAPES)
    def input_match(): return tuple(common.digest(host_bytes(torch,u)) for u in operands)==hashes
    start=clock(); row['input_prelaunch_exact']=input_match()
    row.update(input_prelaunch_d2h_bytes=payload, input_prelaunch_d2h_wall_s=clock()-start)
    need(row['input_prelaunch_exact'], 'qkv_operand_roundtrip_mismatch'); del raw
    stream=ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    need(bool(stream.value) and torch.npu.current_device()==0,'unexpected_stream_or_device')
    row['phase']='qkv_integer_launches'; output_hashes=[]
    for seq, mark in enumerate((1<<29,-(1<<29)),1):
        t={'sequence':seq,'sentinel':mark}; row['launches'].append(t)
        seed=torch.full(SHAPES[-1],mark,dtype=torch.int32,device='cpu'); start=clock()
        out.copy_(seed); torch.npu.synchronize(); t.update(sentinel_h2d_bytes=Y_BYTES,sentinel_h2d_and_sync_wall_s=clock()-start)
        start=clock(); t['sentinel_prelaunch_exact']=host_bytes(torch,out)==struct.pack('<i',mark)*344064
        t.update(sentinel_prelaunch_d2h_bytes=Y_BYTES,sentinel_prelaunch_d2h_wall_s=clock()-start)
        need(t['sentinel_prelaunch_exact'],'qkv_i32_sentinel_missing')
        start=clock(); rc=lib.fa910a_launch(handle,sym.encode('ascii'),24,*(u.data_ptr() for u in tensors),stream)
        t['launch_rc']=rc; need(rc==0,'qkv_integer_kernel_launch_failed'); rc=lib.fa910a_sync(stream)
        t.update(sync_rc=rc,launch_and_sync_wall_s=clock()-start); need(rc==0,'qkv_integer_kernel_sync_failed')
        start=clock(); y=host_bytes(torch,out); t.update(readback_d2h_bytes=len(y),readback_wall_s=clock()-start)
        t.update(compare_output(y))
        t['sentinel_words_remaining']=sum(v==mark for v, in struct.iter_unpack('<i',y))
        output_hashes.append(t['got_i32_mn_sha256'])
        need(t['words']==344064 and t['sentinel_words_remaining']==t['mismatching_i32_words']==0 and
             t[witness_field] and t['exact_accumulator_match'] and t['max_abs_i32_difference']==0 and t['got_i32_mn_sha256']==t['expected_i32_mn_sha256']==expected_sha,
             'qkv_i32_mismatch')
    row.update(repeat_i32_words_identical=output_hashes==[expected_sha,expected_sha],
               peak_allocated_bytes=torch.npu.max_memory_allocated(0),peak_reserved_bytes=torch.npu.max_memory_reserved(0))
    start=clock(); row['operands_unchanged']=input_match()
    row.update(input_audit_d2h_bytes=payload,input_audit_d2h_wall_s=clock()-start)
    need(row['repeat_i32_words_identical'] and row['operands_unchanged'],'qkv_repeat_or_input_changed')
    row['phase']='complete'


def run_case(torch, torch_npu, plat, tik, llvm, lib, row):
    row.update(phase='qkv_hardware_capacity'); row.update(capacity(plat, lib))
    with build(tik, llvm, row) as (path, sym):
        handle = register_verified(lib, path, sym, row)
        row['phase'] = 'qkv_synthetic_fixture'
        start = clock(); raw = synthetic_operands(); row['fixture_prepare_wall_s'] = clock() - start
        measure_registered(torch, torch_npu, lib, handle, sym, raw, compare_synthetic, EXPECTED,
                           'signed_witness_match', row)


def main():
    ap=argparse.ArgumentParser(description=__doc__); mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe',action='store_true'); mode.add_argument('--diagnostic-only',action='store_true')
    if ap.parse_args().describe:
        print(json.dumps(dict(scope=SCOPE,run_id=RUN_ID,not_executed=True,**slab.describe()),sort_keys=True)); return 0
    common.check_private_runtime_root(ROOT,__file__)
    need(__debug__ and all(Path(mod.__file__).resolve()==ROOT/file for mod,file in
         ((fx,'qkv_i8_fixture.py'),(slab,'qkv_i8_slab.py'),(common,'run_i8_micro.py'))),'wrong_staged_source')
    need(common.read_small(ROOT/'launcher-started',64,private=True)==(RUN_ID+'\n').encode(),'wrong_launch_intent')
    started=clock(); boot=common.BOOT.read_text().strip(); signal.signal(signal.SIGTERM,common.stop_on_term)
    def record(name, data): common.write_new(ROOT/name,(json.dumps(data,sort_keys=True,allow_nan=False)+'\n').encode())
    report=dict(schema='h3.convrot.integer_probe/v1',scope=SCOPE,run_id=RUN_ID,completed=False,exact_accumulator_match=False,
                phase='lease_and_sources',trials=[],precision_accepted=False,model_forwards=0,model_asset_loaded=False,
                service_started=False,collectives=0,timing_scope='host wall incl sync; explicit copies separately; no profiler or kernel event time')
    rc=1
    try:
        pins={name:common.digest(common.read_small(ROOT/name,common.SOURCE_LIMIT,private=True)) for name in SOURCES}
        gate=json.loads(common.read_small(ROOT/'execution-gate.json',8192,private=True))
        admission=handoff(gate,boot_id=boot,now_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME),source_hashes=pins)
        record('attempt.json',dict(schema='h3.convrot.integer_attempt/v1',scope=SCOPE,run_id=RUN_ID,pid=os.getpid(),boot_id=boot,
                                   boottime_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME),sources=pins,**admission))
        sdk=common.SDK.resolve(strict=True)
        need(common.digest(common.read_small((common.SDK/'set_env.sh').resolve(strict=True),common.SOURCE_LIMIT))==gate['cann_env_sha256']==CANN_SHA and
             common.digest(common.read_small(common.BRIDGE,4<<20))==common.BRIDGE_SHA,'qkv_sdk_or_bridge_changed')
        report.update(sdk_env_sha256=CANN_SHA,bridge_sha256=common.BRIDGE_SHA)
        def measure(torch,torch_npu,plat,tik,llvm,lib):
            report['phase']='qkv_full_width'; row={'shape_mkn':[16,5376,21504],'launches':[]}; report['trials'].append(row)
            run_case(torch,torch_npu,plat,tik,llvm,lib,row)
        common.with_checked_runtime(report,sdk,measure)
        report.update(completed=True,exact_accumulator_match=True,phase='qkv_integer_complete_not_approved'); rc=0
    except Exception as exc:
        report.update(error_type=type(exc).__name__,error_code=common.native_failure_code(exc))
        common.write_new(ROOT/'private-error.txt',(type(exc).__name__+': '+str(exc)).encode(errors='replace')[:8192])
    report['diagnostic_wall_s']=clock()-started; record('receipt.json',report); return rc


if __name__=='__main__':
    sys.exit(main())
