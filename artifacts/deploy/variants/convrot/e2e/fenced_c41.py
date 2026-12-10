"""C41: separate qualified attempt reusing C36 sealed kernels, explicit torch
submission fence before every raw bridge launch (cost INCLUDED in timings).
Both synthetic admission and the real A/B/A use otherwise unchanged C36 code.
The process-local wrapper is restored in finally. This is not a C36 replay.
"""
from contextlib import ExitStack
import ctypes
import json
from pathlib import Path
import sys
import warnings

import run_i8_micro as c
import run_resident_qkv as old
import bench_fused_c36 as b

RUN='e2e20261210c41';ROOT=Path('/home/h3-convrot-i8-'+RUN);ORIGINAL=Path('/home/h3-convrot-i8-e2e20261210c36')
OBJ={16:'b6b235687efcb6324d254475afbc37103f7b73dfd31592b72cb8b5ce307104b6',1024:'bdbce2d161a70173fd17233ba40164b35830a4ac9decd26c05e2b48e8246de23'}

def measure(torch,npu,plat,tik,llvm,lib):
    import activation_lane as ai
    import bench_packed_qkv as audit
    torch.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'}); torch.set_warn_always(True);warnings.filterwarnings('error',message=r'(?i).*(fall.?back|not.*supported).*CPU.*'); stream=ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    prev=audit.word_store
    try:audit.word_store=ai.word_store;b.R['baseline_rne']=audit.test_store(torch)
    finally:audit.word_store=prev
    with ExitStack() as stack:
        orig=b.launch
        def fence(lib,h,symbol,stream,args):
            if symbol.startswith(b'h3_convrot_epi_'): torch.npu.synchronize()
            orig(lib,h,symbol,stream,args)
        try:
            b.launch=fence
            for m in [16,1024]:
                b.R['phase']='sealed_and_synthetic_'+str(m);name='h3_convrot_epi_m%d_n21504_r16c256_b24'%m; stem=ORIGINAL/('build-m%d'%m)/'kernel_meta'/name
                raw=c.read_generated(stem.with_suffix('.o'),2<<20,root=ORIGINAL);meta=c.read_generated(stem.with_suffix('.json'),65536,root=ORIGINAL);assert c.digest(raw)==OBJ[m];row=b.R['shapes'][str(m)]={};h,s=stack.enter_context(b.registered(c,lib,raw,meta,name,row));b.synthetic(torch,npu,lib,h,s,stream,m,row)
            b.real(torch,npu,lib,stack,h,s,stream,old,c)
        finally:b.launch=orig

def main():
    c.check_private_runtime_root(ROOT,__file__);assert (ROOT/'launcher-started').read_text().strip()==RUN and c.digest(c.read_small(c.BRIDGE,4<<20))==c.BRIDGE_SHA
    b.ROOT=ROOT;b.R.update(schema='h3.convrot.fenced_c41/v1',run_id=RUN,scope='fresh private true QKV fenced single-epilogue contrast; reused C36 object; NOT a layer or clip')
    try:c.with_checked_runtime(b.R,c.SDK.resolve(strict=True),measure);b.R.update(completed=True,phase='complete_fenced')
    except Exception as e:b.R.update(completed=False,error=str(e)[:400],error_type=type(e).__name__)
    b.record('receipt',b.R);return int(not b.R['completed'])
if __name__=='__main__':sys.exit(main())
