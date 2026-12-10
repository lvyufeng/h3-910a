"""C33: single-card resident QKV with production M1024 kernel and pinned C02 stations.

Diagnostic input (16 frozen rows repeated 64 times); real saved block-0 weight,
not a layer forward. CPU only reads/packs static bytes and creates test inputs.
All arithmetic between input and output is on the NPU. No CPU oracle in timing.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import real_qkv as rq
import real_qkv_inputs as p
import run_i8_micro as common
from static_weight_pack import pack_static_weight

ROOT = Path('/home/h3-convrot-i8-e2e20261210c33')
OLD = Path('/home/h3-convrot-i8-i8prod20261208c03m')
NAME = 'h3_convrot_i8_m1024_k5376_n21504_b24_kc384'
OBJ = '31f9581e1221c35fb030c361f502d42c6cbaf050a22d1ada8331763dd235328c'
META = 'aa31cdf79bdc3a1b5e725e2c42b0d8d66144b9f3fa90f60881af24f8cbd54ad5'
GOLD = {'input':'655688032779d631e394daa73ccba8c0c11ffe4b650bf8cf54bd0c1271789052',
        'q':'471c4237aed3123a09a72196a7d0b0dc1bc43baac44029c8d019ec54f87f0f38',
        'scale':'1078e15f196f2a69666c30512ced455094dd526b73e0474f91111bb96edda5bb',
        'i32':'60a12a0c9458070fe6a3e5dbc3f7ef070193ec132a6b45947bf0db02d02781e0',
        'bf16':'5d87ef82da31095627fe1c94fe7c629613606cea7c3ea11e23aa369b807e1b52'}
SHA_PACK = 'bab768a5fe3837e1230b4e3c36292f016ed3ef0bbbc4c4241ae916b53d643571'
K, N, M = 5376, 21504, 1024
R = {'run_id':ROOT.name.split('i8-')[1], 'scope':'real block0 resident QKV on card0 with repeated C02 synthetic rows; not an E2E or CUDA comparison', 'completed':False, 'no_cpu_gemm':True, 'no_requantization_of_weights':True, 'kernel_sha256':OBJ, 'case':'native BF16 output dtype'}


def gate_bytes(raw, key, repeat=1):
    if len(raw) % repeat:
        raise ValueError('invalid repeat extent')
    width = len(raw)//repeat
    view = memoryview(raw)
    digests = [hashlib.sha256(view[i*width:(i+1)*width]).hexdigest() for i in range(repeat)]
    R.setdefault('stations',{})[key] = {'block0_sha':digests[0], 'all_groups_match':all(h==GOLD[key] for h in digests),'groups_of_16':repeat}
    common.require(all(h==GOLD[key] for h in digests), 'mismatch_'+key)


def run(torch, torch_npu, plat, tik, llvm, lib):
    import activation_aicore as ai
    import bench_packed_qkv as audit
    from packed_epilogue import _operands, _scaled
    ck_activation_i8, word_store = ai.ck_activation_i8, ai.word_store
    # The bitwise-and implementation in C32 hit AI_CPU. Never time it here.
    audit.word_store=word_store  # process-local; test_store must exercise the actual candidate
    def test_store(torch): return audit.test_store(torch)
    import numpy as np
    import warnings
    torch.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
    torch.set_warn_always(True)
    warnings.filterwarnings('error',message=r'(?i).*(fall.?back|fall back|not.*supported).*CPU.*')
    R['phase']='word_store_gate'; R['rne_word_store']=test_store(torch)
    R['case']='BF16 output encoded as exact int16 storage words (not FP16 output, no BF16 arithmetic)'
    def finalize(y, xs, ws, packed):
        z, ws, _ = _operands(y, xs, ws, 'bf16', None)
        if packed:
            f=_scaled(z,xs.view(1,1,M,1),ws.view(1,N//16,1,16),None,torch.float32)
            return word_store(torch,f).permute(0,2,1,3).contiguous().view(M,N)
        dense=z.permute(0,2,1,3).contiguous().view(M,N)
        return word_store(torch,_scaled(dense,xs[:,None],ws,None,torch.float32))
    def dense_first_epilogue(y,xs,ws): return finalize(y,xs,ws,False)
    def packed_epilogue(y,xs,ws): return finalize(y,xs,ws,True)
    def raw(t): return t.detach().cpu().contiguous().numpy().tobytes()
    R['phase'] = 'load_exact_qkv'
    with rq.checked_file(p.WEIGHTS_PATH,p._check_file) as (fd,st):
        header,off,_=rq.read_header(fd,st.st_size,expected_length=p.HEADER_SIZE,expected_sha=p.HEADER_SHA)
        (name,wm),(scale,sm)=rq.locate_qkv(rq.tensor_table(header,off,st.st_size))
        common.require((name,scale)==(p.WEIGHT_NAME,p.SCALE_NAME),'weight_name')
        wb,sb=rq.read_range(fd,wm),rq.read_range(fd,sm)
    common.require(common.digest(wb)==p.WEIGHT_SHA and common.digest(sb)==p.SCALE_SHA,'weight_or_scale_sha')
    wp=pack_static_weight(wb,N,K); common.require(common.digest(wp)==SHA_PACK,'packed_weight_sha'); del wb
    dev='npu:0'; w=torch.frombuffer(wp,dtype=torch.int8).view(N//64,K//32,64,32).to(dev)
    ws=torch.frombuffer(bytearray(sb),dtype=torch.float32).to(dev); aux=[torch.full((32,),v,dtype=torch.int8,device=dev) for v in (17,-19)]
    x=np.array([[math.sin(.001*((m+1)*(i+3))+.37*20261208%1.) for i in range(K)] for m in range(16)],dtype='<f4'); gate_bytes(x.tobytes(),'input')
    x=torch.from_numpy(x).to(dev); t0=time.perf_counter(); q,s=ck_activation_i8(x); torch.npu.synchronize(); R['first_activation16_s']=time.perf_counter()-t0
    gate_bytes(raw(q),'q'); gate_bytes(raw(s),'scale'); del q,s
    x=x.repeat(M//16,1); y=torch.empty((N//16,M,16),dtype=torch.int32,device=dev)
    R['phase']='load_existing_integer_kernel'
    stem=OLD/'build-prod/kernel_meta'/NAME
    obj=common.read_generated(stem.with_suffix('.o'),2<<20,root=OLD); mt=common.read_generated(stem.with_suffix('.json'),65536,root=OLD)
    common.require(common.digest(obj)==OBJ and common.digest(mt)==META,'bad_saved_object'); symbol=common.exact_kernel_metadata(obj,json.loads(mt),NAME,block_dim=24).encode('ascii')
    with common.sealed_kernel_object(obj) as (_,path):
        handle=lib.fa910a_register(os.fsencode(path),symbol); common.require(bool(handle),'no_handle')
        st=ctypes.c_void_p(torch.npu.current_stream().npu_stream)
        def forward(epi,verify=False):
            q,s=ck_activation_i8(x); a=q.view(M,K//32,32).transpose(0,1).contiguous()
            if verify:
                R['phase']='activation_words_1024'; gate_bytes(raw(q),'q',64); gate_bytes(raw(s),'scale',64)
                common.exact_gm_operands(torch,torch_npu,(a,w,*aux,y),((K//32,M,32),(N//64,K//32,64,32),(32,),(32,),(N//16,M,16)))
                y.fill_(1<<29)
            torch.npu.synchronize(); rc=lib.fa910a_launch(handle,symbol,24,*(v.data_ptr() for v in (a,w,*aux,y)),st); common.require(rc==0,'gemm_launch')
            common.require(lib.fa910a_sync(st)==0,'gemm_sync')
            if verify:
                R['phase']='int32_words'; gate_bytes(raw(y.transpose(0,1).contiguous().view(M,N)),'i32',64)
            if verify: R['phase']='output_words'
            z=epi(y,s,ws); torch.npu.synchronize()
            if verify: gate_bytes(raw(z.cpu().view(torch.int16)),'bf16',64)
        # First verify all five stations; never accept timings if the resident
        # chain offloads work to AI_CPU or crosses to host. Profiling is untimed.
        for epi in (dense_first_epilogue,packed_epilogue): forward(epi,True)
        R['phase']='resident_path_profile'; audit.ROOT=ROOT
        R['residency_audit']=audit.profile_residency(torch,(lambda: forward(dense_first_epilogue),lambda: forward(packed_epilogue)),M)
        for label,epi in [('dense_before',dense_first_epilogue),('packed_candidate',packed_epilogue),('dense_after',dense_first_epilogue)]:
            R['phase']=label; forward(epi,True); values=[]
            for _ in range(7):
                torch.npu.synchronize(); t0=time.perf_counter(); forward(epi); values.append(time.perf_counter()-t0)
            R.setdefault('hot',{})[label]={'median_s':statistics.median(values),'samples_s':values}
    R.update(completed=True, phase='complete', peak_allocated=torch.npu.max_memory_allocated(0),peak_reserved=torch.npu.max_memory_reserved(0))


def main():
    common.check_private_runtime_root(ROOT,__file__)
    common.require((ROOT/'launcher-started').read_text().strip()==R['run_id'],'wrong_intent')
    common.require(common.digest(common.read_small(common.BRIDGE,4<<20))==common.BRIDGE_SHA,'bridge_sha')
    try:
        common.with_checked_runtime(R,common.SDK,run)
    except Exception as e:
        R.update(error_type=type(e).__name__,error=str(e)[:650]); import traceback
        common.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-8000:])
    common.write_new(ROOT/'receipt.json',(json.dumps(R,sort_keys=True,indent=2)+'\n').encode());return int(not R['completed'])


if __name__=='__main__': sys.exit(main())
