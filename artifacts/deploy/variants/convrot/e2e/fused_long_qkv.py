"""Guarded, private C41 writeback for one tiled QKV, no new kernels or store mutation.

Wrap a live immutable_pack_cache.cached_transients policy with registered(), then
with adapter.layer(i, fused=True/False, trace=None/dict) as layer use the ordinary
long_block._once. Each layer forwards all non-QKV methods to the original borrow.
The 1024-row GEMM ABI is padded independently of the true global key mask.
"""
from __future__ import annotations
from contextlib import contextmanager
import ctypes,hashlib,json,os,threading
from pathlib import Path
if __package__:
    from . import immutable_pack_cache as ipc, activation_lane as lane
else:
    import immutable_pack_cache as ipc, activation_lane as lane
ls=ipc.ls;bp=ls.bp;common=bp.common
M,H,N=1024,5376,21504
OLD=Path('/home/h3-convrot-i8-e2e20261210c36')
ES='h3_convrot_epi_m1024_n21504_r16c256_b24'
OBJ='bdbce2d161a70173fd17233ba40164b35830a4ac9decd26c05e2b48e8246de23';META='a43ad00315b69296d798e7aff02a5be91a3ae6663a1fcf544903b5fb339c697c'

def need(ok,reason):
    if not ok:raise ValueError(reason)

def extents(live,padded):
    need(type(live) is int and type(padded) is int and 0<live<=padded and padded==(live+63)//64*64,'bad FL2VA geometry')
    return [(min(M,padded-i),max(0,min(M,live-i))) for i in range(0,padded,M)]

def padded_input(t,x):
    n=len(x);need(x.ndim==2 and 0<n<=M and x.shape[1]==H and x.is_contiguous() and x.storage_offset()==0,'QKV tile geometry or offset')
    return x if n==M else t.nn.functional.pad(x,(0,0,0,M-n))

def _sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy()).hexdigest()

class _Layer:
    def __init__(self,adapter,borrow,fused,trace):self.a,self.b,self.fused,self.trace=adapter,borrow,fused,trace;self.calls=[]
    def aux(self,key):return self.b.aux(key)
    def project(self,key,x,*,diagnostic=False):
        if key!='qkv':return self.b.project(key,x,diagnostic=diagnostic)
        need(diagnostic is True,'diagnostic only');ad=self.a;ad.check();st=self.b._store;slot=self.b._slot();t=st._torch;np=st._npu
        bp._runtime_guard(t);need(t.is_inference_mode_enabled() and x.dtype==t.float32 and x.device==t.device('npu:0') and not x.requires_grad and np.get_npu_format(x) in (0,2),'input runtime/format');n=len(x);self.calls.append(n)
        if not self.fused:words=self.b.project('qkv',x,diagnostic=True)
        else:
            block=padded_input(t,x);q,scale=lane._activation_math(t,block);packed=q.view(M,H//32,32).transpose(0,1).contiguous();s=bp.SPECS['qkv'];w=slot[s.layer+'.weight'];ws=slot[s.layer+'.weight_scale'].view(N);y=t.empty((N//16,M,16),dtype=t.int32,device=x.device)
            args=(packed,w,*st._aux,y);common.exact_gm_operands(t,np,args,((H//32,M,32),(N//64,H//32,64,32),(32,),(32,),(N//16,M,16)));stream=ctypes.c_void_p(t.npu.current_stream().npu_stream);need(bool(stream.value),'no stream');h,sym=st._regs['qkv']
            # _FencedBridge synchronizes torch before *both* raw launches.
            need(st._fenced.fa910a_launch(h,sym,s.blocks,*(v.data_ptr() for v in args),stream)==0 and st._fenced.fa910a_sync(stream)==0,'GEMM refused')
            out=t.empty((M,N),dtype=t.int16,device=x.device);args=(y,scale,ws,st._aux[0],out);intervals=[]
            for v,shape,dtype in zip(args,((N//16,M,16),(M,),(N,),(32,),(M,N)),(t.int32,t.float32,t.float32,t.int8,t.int16),strict=True):
                ls._pointer_ok(v,np,shape,dtype);p=v.data_ptr();z=p+v.numel()*v.element_size();need(all(z<=lo or hi<=p for lo,hi in intervals),'aliased fused GM');intervals.append((p,z))
            need(st._fenced.fa910a_launch(ad.eh,ad.es,24,*(v.data_ptr() for v in args),stream)==0 and st._fenced.fa910a_sync(stream)==0,'writeback refused');words=out[:n]
        if self.trace is not None:self.trace.append({'rows':n,'qkv_input_fp32_sha256':_sha(x),'qkv_all_words_sha256':_sha(words)})
        return words

class _Adapter:
    def __init__(self,policy,auth,h,sym):self.policy,self.auth,self.eh,self.es=policy,auth,h,sym;self.owner=(os.getpid(),threading.get_ident());self.active=False;self.closed=False
    def check(self):
        need(not self.closed and self.eh and self.owner==(os.getpid(),threading.get_ident()),'closed, failed, or shared adapter');ls._authorize(self.auth)
    @contextmanager
    def layer(self,index,*,fused,trace=None):
        self.check();need(not self.active and type(fused) is bool and (trace is None or isinstance(trace,list)),'ambiguous borrow');self.active=True
        try:
            with self.policy.layer(index) as borrow:yield _Layer(self,borrow,fused,trace)
        except BaseException:self.closed=True;raise
        finally:self.active=False

@contextmanager
def registered(policy,*,authorize,receipt):
    ls._authorize(authorize);need(isinstance(policy,ipc._Candidate),'requires live C48 immutable policy');policy._source_identity();st=policy.st;st._thread_guard();bp._runtime_guard(st._torch);lib=st._fenced.lib
    need(st._plan.active is None and not st._plan.closed and not st._plan.failed,'store unsuitable');stem=OLD/'build-m1024/kernel_meta'/ES
    obj=common.read_generated(stem.with_suffix('.o'),2<<20,root=OLD);meta=common.read_generated(stem.with_suffix('.json'),65536,root=OLD);need((bp.digest(obj),bp.digest(meta))==(OBJ,META),'C41/C42 fused object changed');symbol=common.exact_kernel_metadata(obj,json.loads(meta),ES,block_dim=24).encode();common.device_kernel_span(obj,symbol.decode())
    with common.sealed_kernel_object(obj) as (_,path):
        h=lib.fa910a_register(os.fsencode(path),symbol);need(bool(h),'sealed register');receipt.update(name=ES,sha256=OBJ,metadata_sha256=META,compiled=False,block_dim=24,registered=True)
        a=_Adapter(policy,authorize,h,symbol)
        try:yield a
        finally:a.closed=True;a.eh=None;st._torch.npu.synchronize()
