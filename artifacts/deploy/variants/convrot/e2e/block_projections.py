"""Block-0 ConvRot projection diagnostics on *one* admitted Ascend910A, no build.

No composed block, attention, activation capture, ADA/norm, NFE or production
claim. In particular the model calls linear_input_act(fc2, fc1(x), 'swiglu');
this module does NOT know the live CK fused SwiGLU rounding/layout/dispatch.
fc2 here takes an independent post-activation FP32 fixture, never fc1 output.
Input is finite FP32, output is exact RNE BF16 storage words (torch.int16), not
FP16 or a floating tensor usable by the next op. No CPU projection fallback.

Run via a fresh authorized launcher (C37), or call run_four_diagnostics inside
run_i8_micro.with_checked_runtime. Weights, operands and full outputs never
leave the target. Timed samples exclude one-time loading and untimed oracles;
without the caller's separate profiler pass they do not establish residency.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import sys
import time
import warnings

if __package__:
    from . import activation_lane as lane
    from .static_weight_pack import pack_static_weight
    from .. import real_qkv as rq, real_qkv_inputs as pins, run_i8_micro as common
else:  # flat sources in a new, private on-host run root
    import activation_lane as lane
    from static_weight_pack import pack_static_weight
    import real_qkv as rq, real_qkv_inputs as pins, run_i8_micro as common

M = 1024
RUN = 'e2e20261210c37'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
FULL_SHA = 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'
MARKER_SHA = '51f7f64504a163956dc116c3bff5b713ad964ada2a4336950fb15aed82a5cb4f'


@dataclass(frozen=True)
class Spec:
    layer: str
    k: int
    n: int
    blocks: int
    chunk: int
    suffix: str
    obj_sha: str
    meta_sha: str
    weight_sha: str
    scale_sha: str

    @property
    def stem(self):
        return f'h3_convrot_i8_m1024_k{self.k}_n{self.n}_b{self.blocks}_kc{self.chunk}'

    @property
    def prefix(self):
        return 'blocks.0.' + self.layer


SPECS = {
    'qkv': Spec('attn.qkv_proj',5376,21504,24,384,'m',
                '31f9581e1221c35fb030c361f502d42c6cbaf050a22d1ada8331763dd235328c',
                'aa31cdf79bdc3a1b5e725e2c42b0d8d66144b9f3fa90f60881af24f8cbd54ad5',
                pins.WEIGHT_SHA,pins.SCALE_SHA),
    'out': Spec('attn.out_proj',7168,5376,21,128,'j',
                '597506110f121b61255a6535513a58d8413e622cf1b760f02784d8a1e6550719',
                'e90c5c71e3bae66f06e9bb54909bd7816d7735a380cb908fff6e787b4ae80062',
                '1b58351a7db2ef5a2a969e77636eab2a3410223b1b9d4436d3c2215fd1dd5375',
                'dbb0d30dd3d6f7e3aa87205cf00b160a1dd065c901dadd7fbfc38b377e47588a'),
    'fc1': Spec('mlp.fc1',5376,28672,16,384,'o',
                'bdc290924cfe711c0a8fc820cdfb9fe0e950f68e4e80c9b293a8dc644197ccc4',
                'f13c79d2224a08d6a977290caa1e38767b13040dda80f5f2b48adf7f5e7fb4ad',
                '60c29224582b9704bc9cf20994da99f004f84f231086844964d738669d2bfef5',
                '1572e5b86f714a9f601db7a68ea31a5cfa1ecb0f610af5528c0b0822349f531b'),
    'fc2': Spec('mlp.fc2',14336,5376,21,128,'k',
                '692fd359474dfc2c33400048032c75366ba8eafbb053da2dd3153641530c2559',
                '21aa352ee2c04e379f9314ac117b883a542f7a7dc81269d8162408d86fc8712b',
                '4e39d2d608d82d52b9ba9160240c97d800a8dec12edbf2446c939bb7e23ae6c5',
                '07114db6cbb18b5677eaead846aa629276055c262d4ae158d1d2b8e88cb88a38'),
}


def need(ok, code):
    if not ok:
        raise ValueError(code)


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def _require_host():
    need(socket.gethostname()==pins.HOST and os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='0'
         and sys.byteorder=='little', 'requires explicitly leased ascend58 physical card 0')


def _resolve(table,s):
    names = {s.prefix + tail: (dt,shape) for tail,dt,shape in
             [('.weight','I8',[s.n,s.k]),('.weight_scale','F32',[s.n,1]),('.comfy_quant','U8',[72])]}
    need({n for n in table if n.startswith(s.prefix+'.')}==set(names),'unexpected projection fields/bias')
    for name,(dtype,shape) in names.items():
        m=table[name]
        need(m['dtype']==dtype and m['shape']==shape, 'projection dtype/shape changed: '+name)
    return tuple(table[n] for n in names)


@contextmanager
def trusted_checkpoint():
    """A single pinned descriptor throughout; machine, owner, inode, full SHA, header and offsets bound."""
    _require_host()
    with rq.checked_file(pins.WEIGHTS_PATH,pins._check_file) as (fd,st):
        h=hashlib.sha256(); pos=0
        while pos<st.st_size:
            buf=os.pread(fd,min(8<<20,st.st_size-pos),pos)
            need(bool(buf),'unexpected EOF while verifying checkpoint'); h.update(buf); pos+=len(buf)
        need(h.hexdigest()==FULL_SHA,'full deployed artifact identity changed')
        header,off,_=rq.read_header(fd,st.st_size,expected_length=pins.HEADER_SIZE,expected_sha=pins.HEADER_SHA)
        table=rq.tensor_table(header,off,st.st_size)
        for s in SPECS.values(): _resolve(table,s)
        yield fd,table


def _read_projection(ck,s):
    import numpy as np
    fd,table=ck; wm,sm,mm=_resolve(table,s)
    w,sc,marker=(rq.read_range(fd,meta) for meta in (wm,sm,mm))
    need((digest(w),digest(sc),digest(marker))==(s.weight_sha,s.scale_sha,MARKER_SHA),'projection payload digest')
    wsc=np.frombuffer(sc,'<f4'); need(np.isfinite(wsc).all(),'nonfinite weight scale')
    return w,sc,{'weight_offset_absolute':[wm['begin'],wm['end']], 'scale_offset_absolute':[sm['begin'],sm['end']],
                 'weight':s.prefix+'.weight','weight_sha256':s.weight_sha,'scale_sha256':s.scale_sha,'marker_sha256':MARKER_SHA}


def _diagnostic_only(diagnostic):
    need(diagnostic is True,'diagnostics only; live activation/fused SwiGLU contract is not established')


def _runtime_guard(torch):
    _require_host()
    need(torch.npu.device_count()==1 and torch.npu.current_device()==0 and torch.npu.get_device_name(0)=='Ascend910A'
         and not torch.distributed.is_initialized() and not torch.is_autocast_enabled('npu')
         and torch.npu.is_jit_compile_false() and not torch.npu.matmul.allow_hf32 and not torch.npu.conv.allow_hf32,
         'unadmitted single-card inference modes')


class ResidentProjection:
    """Callable only inside load_projection's context. Each tile has its own I32 output storage."""
    def __init__(self,torch,npu,lib,s,handle,symbol,packed,ws,aux):
        self.torch,self.npu,self.lib,self.s=torch,npu,lib,s
        self.handle,self.symbol=handle,symbol
        self.w,self.ws,self.aux=packed,ws,aux

    def __call__(self,x,*,diagnostic=False,stations=False):
        _diagnostic_only(diagnostic); _runtime_guard(self.torch)
        t,npu,s=self.torch,self.npu,self.s
        need(self.handle and x.device==t.device('npu:0') and x.dtype==t.float32 and x.is_contiguous()
             and x.ndim==2 and 0<x.shape[0] and x.shape[1]==s.k and x.storage_offset()==0 and not x.requires_grad
             and npu.get_npu_format(x) in (0,2),'expected dense FP32 positive M and matching K on physical 0')
        need(not stations or x.shape[0]==M,'full station output restricted to one complete tile')
        with t.inference_mode():
            outputs=[]
            for start in range(0,x.shape[0],M):
                block=x[start:start+M]; live=len(block)
                if live!=M: block=t.nn.functional.pad(block,(0,0,0,M-live))
                # Unlike the public C35 entry, its internal math is width-independent.
                # Every K must end on a complete 256-channel group; rowscale spans ALL of K.
                q,scale=lane._activation_math(t,block)
                a=q.view(M,s.k//32,32).transpose(0,1).contiguous()
                y=t.empty((s.n//16,M,16),device=x.device,dtype=t.int32)
                args=(a,self.w,*self.aux,y)
                common.exact_gm_operands(t,npu,args,((s.k//32,M,32),(s.n//64,s.k//32,64,32),(32,),(32,),(s.n//16,M,16)))
                stream=ctypes.c_void_p(t.npu.current_stream().npu_stream)
                need(self.lib.fa910a_launch(self.handle,self.symbol,s.blocks,*(z.data_ptr() for z in args),stream)==0, 'i8 launch')
                need(self.lib.fa910a_sync(stream)==0,'i8 stream sync')
                acc=y.transpose(0,1).contiguous().view(M,s.n)
                f=acc.float().mul_(scale.view(M,1)).mul_(self.ws.view(1,s.n)).add_(0.0)
                out=lane.word_store(t,f)
                if stations: return out,acc,q,scale
                outputs.append(out[:live])
            return outputs[0] if len(outputs)==1 else t.cat(outputs)


@contextmanager
def load_projection(torch,npu,lib,ck,key):
    """Per-projection resident context; no compiler, disk cache, or model substitution."""
    _runtime_guard(torch); s=SPECS[key]; w,sc,meta=_read_projection(ck,s)
    packed=pack_static_weight(w,s.n,s.k); meta['packed_weight_sha256']=digest(packed)
    dw=torch.frombuffer(packed,dtype=torch.int8).view(s.n//64,s.k//32,64,32).to('npu:0')
    ws=torch.frombuffer(bytearray(sc),dtype=torch.float32).to('npu:0')
    aux=tuple(torch.full((32,),v,dtype=torch.int8,device='npu:0') for v in (17,-19))
    old=Path('/home/h3-convrot-i8-i8prod20261208c03'+s.suffix); stem=old/'build-prod/kernel_meta'/s.stem
    obj=common.read_generated(stem.with_suffix('.o'),2<<20,root=old); md=common.read_generated(stem.with_suffix('.json'),65536,root=old)
    need((digest(obj),digest(md))==(s.obj_sha,s.meta_sha),'unverified retained C03 object or metadata')
    sym=common.exact_kernel_metadata(obj,json.loads(md),s.stem,block_dim=s.blocks).encode('ascii')
    with common.sealed_kernel_object(obj) as (_,path):
        handle=lib.fa910a_register(os.fsencode(path),sym); need(bool(handle),'failed kernel registration')
        proj=ResidentProjection(torch,npu,lib,s,handle,sym,dw,ws,aux)
        proj.metadata=meta; proj.reference_bytes=(w,sc)  # only for independent, untimed oracle
        try: yield proj
        finally:
            torch.npu.synchronize(); proj.handle=None; proj.w=proj.ws=proj.aux=proj.reference_bytes=None


# Independent non-GEMM oracle: two nonzero features per row in rotated space.
# H4 is symmetric/involutory. Its 4th Kronecker power divided by 16 is its own
# inverse, so we can construct the unrotated input without calling C35 (or CK).
_H4=((1,1,1,-1),(1,1,-1,1),(1,-1,1,1),(-1,1,1,1))

def sparse_fixture(k,rows=M):
    import numpy as np
    need(k>=512 and k%256==0 and rows>0,'bad sparse fixture shape')
    h=np.array(_H4,np.int8)
    for _ in range(3): h=np.kron(h,np.array(_H4,np.int8))
    x=np.zeros((rows,k),'<f4'); ids=np.empty((rows,2),np.int32); coeff=np.empty((rows,2),np.int8)
    scale=np.ldexp(np.ones(rows,'<f4'),(np.arange(rows)%7-3).astype(np.int32))
    for r in range(rows):
        g=(37*r+3)%(k//256); hgroup=(g+1+r%(k//256-1))%(k//256)
        for j,(group,ch,v) in enumerate(((g,(r*29+11)%256,127 if r%2 else -127),
                                         (hgroup,(r*67+19)%256,(1 if r%3 else -1)*(1+(r*13)%125)))):
            ids[r,j]=group*256+ch; coeff[r,j]=v
            x[r,group*256:(group+1)*256]=h[ch].astype('<f4')*(float(v)*scale[r]/16.)
    return x,ids,coeff,scale


def expected_batch(w,ws,ids,coeff,scale):
    """Untimed: gather two signed bytes per output, not a host matrix multiply."""
    import numpy as np
    a,b=(w[:,ids[:,i]].T.astype(np.int32) * coeff[:,i,None].astype(np.int32) for i in range(2))
    acc=a+b; f=np.multiply(acc.astype('<f4'),scale[:,None],dtype=np.float32)
    np.multiply(f,ws[None,:],out=f); np.add(f,np.float32(0),out=f)
    need(np.isfinite(f).all(),'nonfinite oracle intermediate')
    bits=f.view('<u4'); hi=bits>>16; lo=bits&65535
    words=(hi+((lo>32768)|((lo==32768)&((hi&1)==1)))).astype('<u2')
    return acc,words


def _audit(proj,x,specimen):
    import numpy as np
    _,ids,coeff,scale=specimen; t=proj.torch; s=proj.s
    z,a,q,sc=proj(x,diagnostic=True,stations=True)
    need(tuple(z.shape)==tuple(a.shape)==(M,s.n) and tuple(q.shape)==(M,s.k) and tuple(sc.shape)==(M,),'unexpected shapes')
    need((z.dtype,a.dtype,q.dtype,sc.dtype)==(t.int16,t.int32,t.int8,t.float32) and all(v.device==x.device for v in (z,a,q,sc)),'unexpected device/dtype')
    rawq=q.cpu().numpy(); expected_q=np.zeros_like(rawq); expected_q[np.arange(M)[:,None],ids]=coeff
    need(np.array_equal(rawq,expected_q) and sc.cpu().numpy().tobytes()==scale.tobytes(),'activation/scale golden mismatch')
    w=np.frombuffer(proj.reference_bytes[0],np.int8).reshape(s.n,s.k); ws=np.frombuffer(proj.reference_bytes[1],'<f4')
    # All output words, bounded 16-row checker scratch. All D2H is outside timing.
    ca=a.cpu().numpy(); cz=z.cpu().numpy().view('<u2')
    for r in range(0,M,16):
        sl=slice(r,r+16); ea,ez=expected_batch(w,ws,ids[sl],coeff[sl],scale[sl])
        need(np.array_equal(ea,ca[sl]),'independent I32 mismatch'); need(np.array_equal(ez,cz[sl]),'independent BF16 word mismatch')
    return dict(i32_sha256=digest(ca),bf16_words_sha256=digest(cz),i8_sha256=digest(rawq),scale_sha256=digest(scale),
                input_fp32_sha256=digest(specimen[0]),verified_output_words=M*s.n)


def run_four_diagnostics(torch,npu,lib,*,progress=None,measure=3):
    """Four independent real-weight projections. No model forward, NFE, checkpoint write or raw export."""
    _runtime_guard(torch); need(type(measure) is int and 0<=measure<=9,'bounded measurement count')
    torch.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
    report=progress if progress is not None else {}
    report.update(scope='four independent post-input FP32 diagnostic projections, no model/NFE or CUDA comparison',
                  full_checkpoint_sha256=FULL_SHA,model_forwards=0,collectives=0,nfe_measured=False,
                  profiler_gate_passed=False,performance_accepted=False,production_admitted=False,
                  fc2_contract='unfused independent input AFTER putative SwiGLU; fused CK not simulated or validated',projections={})
    with warnings.catch_warnings(), torch.inference_mode(), trusted_checkpoint() as ck:
        warnings.filterwarnings('error',message=r'(?i).*(fall.?back|fall back|not.*supported).*CPU.*')
        for key,s in SPECS.items():
            report['phase']='projection_'+key; row=report['projections'][key]=dict(mkn=[M,s.k,s.n],block_dim=s.blocks,k_chunk=s.chunk,
                 kernel=s.stem+'__kernel0',kernel_sha256=s.obj_sha,metadata_sha256=s.meta_sha)
            fixture=sparse_fixture(s.k); x=torch.from_numpy(fixture[0]).to('npu:0')
            with load_projection(torch,npu,lib,ck,key) as proj:
                row.update(proj.metadata); row.update(_audit(proj,x,fixture)); samples=[]
                for _ in range(measure):
                    torch.npu.synchronize(); begin=time.perf_counter(); out=proj(x,diagnostic=True)
                    torch.npu.synchronize(); samples.append(time.perf_counter()-begin); del out
                row.update(warm_wall_samples_s=samples,warm_median_s=statistics.median(samples) if samples else None,
                           timing_scope='resident tile only, host call + device sync; diagnostic throughput not E2E',
                           peak_allocated_process_bytes=torch.npu.max_memory_allocated(0))
    report.update(phase='all_four_diagnostic_gates_passed',completed=True); return report


def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--describe',action='store_true'); g.add_argument('--diagnostic-only',action='store_true'); a=p.parse_args()
    if a.describe:
        print(json.dumps({k:dict(mkn=[M,s.k,s.n],stem=s.stem,name=s.prefix) for k,s in SPECS.items()},sort_keys=True)); return 0
    common.check_private_runtime_root(ROOT,__file__); need((ROOT/'launcher-started').read_text().strip()==RUN,'wrong launch marker')
    need(common.digest(common.read_small(common.BRIDGE,4<<20))==common.BRIDGE_SHA,'bridge mismatch')
    common.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode())
    r=dict(run_id=RUN,completed=False); rc=1
    try:
        common.with_checked_runtime(r,common.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:run_four_diagnostics(t,n,lib,progress=r)); rc=0
    except Exception as e:
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:384])
    common.write_new(ROOT/'receipt.json',(json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()); return rc


if __name__=='__main__': sys.exit(main())
