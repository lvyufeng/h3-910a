"""Guarded, target-private attention candidate for the *FP16 diagnostic* Qwen lane.

C56 failed on a strict FP32-operand QK matmul. This module takes the original
FP16 Q/K straight to wide-output MM; never try a narrower result on failure.
Softmax and PV use FP32. PV is broadcast multiplication + FP32 reduction, not
FP32-input cube GEMM or a probability cast to FP16. Reduction order need not
be identical to a CUDA GEMM; do not confer parity from dtype or synthetic tests.

Inside a new one-shot encoder runner use `with attach(torch, private_native,
authorize=auth, report=r) as verify:` around one real encode, then `verify()`.
Do not overwrite its text hook with C56's closure. The original vision wrapper
must still split the two images before either hook sees Q/K/V. `attach` runs
small numerical witnesses before installing either hook; it only changes that
one private native module and restores both functions on every exit. Importing
this file never touches torch, the network, weights, or a device.
"""
from contextlib import contextmanager
from pathlib import Path
import os
import sys

if __package__:
    from . import conditioning as c
else:
    import conditioning as c

# Bounded, one head at a time. FP32 product tile <= 32*1400*72*4 bytes
# for vision, <= 32*734*128*4 for text. Excludes scores, output, temporaries
# and allocator overhead; allocator peaks are a separate target measurement.
PV_ROWS=32


def need(b,msg):
    if not b: raise ValueError(msg)


def _cube(t,q,kt):
    # A missing backend overload/type failure is a rejection, not a reason to
    # widen an already-rounded FP16 result or change ACL_PRECISION_MODE.
    return t.mm(q,kt,out_dtype=t.float32)


def _scores(t,q,k,mm):
    need(q.ndim==k.ndim==2 and k.shape[1]==q.shape[1] and q.dtype==k.dtype==t.float16 and q.device==k.device,'wide QK operand contract')
    scores=mm(t,q.contiguous(),k.contiguous().T)
    need(scores.dtype==t.float32 and scores.device==q.device and tuple(scores.shape)==(q.shape[0],k.shape[0]),'backend did not return wide QK scores');return scores


def _pv(t,p,v):
    need(p.ndim==v.ndim==2 and p.shape[1]==v.shape[0] and p.dtype==t.float32 and v.dtype==t.float16 and p.device==v.device,'FP32 PV operand contract')
    out=t.empty((p.shape[0],v.shape[1]),dtype=t.float32,device=v.device);vf=v.float().contiguous()
    for i in range(0,p.shape[0],PV_ROWS):
        end=min(i+PV_ROWS,p.shape[0]);prod=p[i:end,:,None]*vf[None,:,:]
        need(prod.dtype==t.float32,'PV multiplication narrowed');out[i:end].copy_(prod.sum(dim=1,dtype=t.float32));del prod
    return out


def _attention(t,q,k,v,*,causal,mm):
    b,h,n,d=q.shape;hk=k.shape[1]
    need(b==1 and k.shape==v.shape and k.shape[0]==1 and tuple(k.shape[2:])==(n,d) and hk>0 and h%hk==0 and q.dtype==k.dtype==v.dtype==t.float16 and q.device==k.device==v.device,'GQA attention contract')
    group=h//hk;out=t.empty_like(q,memory_format=t.contiguous_format)
    # Source expands KV heads with repeat_interleave; indexing this immutable
    # source head per Q head preserves the exact mapping without the big copy.
    mask=None
    if causal:
        ids=t.arange(n,device=q.device); mask=ids[None,:]>ids[:,None]
    for head in range(h):
        j=head//group;scaled=_scores(t,q[0,head],k[0,j],mm)*(d**-.5)
        if causal:scaled.masked_fill_(mask,float('-inf'))
        p=t.softmax(scaled,dim=-1,dtype=t.float32);del scaled
        wide=_pv(t,p,v[0,j]);del p
        out[0,head].copy_(wide.to(q.dtype));del wide
    return out


def _witnesses(t,dev,mm):
    proof={}
    # Product 256^2 plus 0.5^2 is exactly representable in FP32, overflows
    # FP16, and is not an integer. Explicitly test *both* Q/K widths.
    for width in (72,128):
        a=t.zeros((32,width),dtype=t.float16);a[:,0]=256;a[:,1]=.5
        s=_scores(t,a.to(dev),a.to(dev),mm);need(bool((s==65536.25).all()),'wide QK exactness witness failed');proof[f'qk_width_{width}']=65536.25
    # .5±2^-13 both round to FP16 .5. True FP32 PV is exactly 1, not 0.
    pp=t.tensor([[.5+2**-13,.5-2**-13]],dtype=t.float32,device=dev)
    vv=t.tensor([[4096.],[-4096.]],dtype=t.float16,device=dev)
    need(float(_pv(t,pp,vv).item())==1.,'probability roundtrip before PV');proof['pv_cancellation']=1.
    p=t.tensor([[2**-26]],dtype=t.float32,device=dev);v=t.tensor([[32768.]],dtype=t.float16,device=dev)
    need(float(_pv(t,p,v).item())==2**-11,'small probability lost');proof['pv_small_probability']=2**-11
    # Zero Q/K gives exact binary weighted averages at lengths 1,2,4,8,16,32.
    # A suffix in KV0 and distinct constants in KV1 test mask/GQA/head mapping.
    q=t.zeros((1,4,32,128),dtype=t.float16,device=dev);k=q[:,:2].contiguous();v=t.full_like(k,4);v[:,0,:16]=2;v[:,0,16:]=34
    causal=_attention(t,q,k,v,causal=True,mm=mm)
    for h in range(4):
        need(bool((causal[0,h,15]==(2 if h<2 else 4)).all()) and bool((causal[0,h,31]==(18 if h<2 else 4)).all()),'causal GQA witness failed')
    full=_attention(t,q,k,v,causal=False,mm=mm);need(bool((full[0,:2]==18).all()) and bool((full[0,2:]==4).all()),'unmasked GQA witness failed');proof['full_and_causal_gqa_exact']=True;return proof


def _call_contract(kind,q,k,v,t,dev,progress):
    need(q.device==k.device==v.device==dev and q.dtype==k.dtype==v.dtype==t.float16,'non-target/precision drift')
    if kind=='vision':
        need(progress['vision_done']<54 and progress['text_done']==0 and tuple(q.shape)==tuple(k.shape)==tuple(v.shape)==(1,16,1400,72),'expected one prepared image; concatenated/padded inputs forbidden')
    elif kind=='text':
        need(progress['vision_done']==54 and progress['text_done']<50 and tuple(q.shape)==(1,64,734,128) and tuple(k.shape)==tuple(v.shape)==(1,8,734,128),'must finish ordered image pairs before causal text')
    else: raise ValueError('unsupported attention kind')


@contextmanager
def attach(t,native,*,authorize,report):
    c._target(authorize)
    name='NPU_encoder_FP16_executed124';root=Path.cwd();f=root/(name+'.py')
    need(root==Path(__file__).resolve().parent and root.parent==Path('/home') and root.name.startswith('h3-convrot-i8-') and root.stat().st_uid==os.geteuid() and root.stat().st_mode&0o777==0o700 and native is sys.modules.get(name) and Path(native.__file__).resolve()==f and not f.is_symlink(),'only new private R124 module may be wrapped')
    c._check_source(native.MiniMaxH3Qwen3VLEncoder,c.NATIVE_ENCODER)
    need(t.npu.device_count()==1 and t.npu.current_device()==0 and t.npu.get_device_name(0)=='Ascend910A' and not t.distributed.is_initialized() and t.is_inference_mode_enabled() and not t.is_autocast_enabled('npu') and not t.npu.matmul.allow_hf32 and not t.npu.conv.allow_hf32 and t.npu.is_jit_compile_false(),'unchecked wide runtime')
    dev=t.device('npu:0');need('wide_attention' not in report,'refuse repeated attachment')
    stats=report['wide_attention']=dict(phase='witnesses',vision_done=0,text_done=0,pv_row_tile=PV_ROWS,source_sha256=c.NATIVE_ENCODER,stock_cuda_compared=False,semantic_scope='one image per call, two images per vision block, contiguous groups of eight Q heads per KV head in language model; scores/scale/softmax/product/reduction FP32, only final output FP16')
    stats['witnesses']=_witnesses(t,dev,_cube);t.npu.synchronize();original_v=native._vision_sdpa_bf16_compatible;original_c=native._scaled_dot_product_attention
    need(all(fn.__module__==name for fn in (original_v,original_c)),'conflicting attention hooks: do not wrap C56 causal assignment');stats['phase']='admitted'
    def run(kind,q,k,v):
        c._permit(authorize);_call_contract(kind,q,k,v,t,dev,stats);stats['phase']=kind+'_'+str(stats[kind+'_done']);y=_attention(t,q,k,v,causal=kind=='text',mm=_cube)
        need(bool(t.isfinite(y).all()),'nonfinite diagnostic attention output');stats[kind+'_done']+=1;return y
    vision=lambda q,k,v:run('vision',q,k,v);text=lambda q,k,v:run('text',q,k,v)
    def verify():
        need((stats['vision_done'],stats['text_done'])==(54,50) and native._vision_sdpa_bf16_compatible is vision and native._scaled_dot_product_attention is text,'incomplete/overridden wide attention')
        stats['phase']='all_encoder_attention_calls_returned';return dict(stats)
    try:
        native._vision_sdpa_bf16_compatible=vision;native._scaled_dot_product_attention=text;yield verify
    finally:
        native._vision_sdpa_bf16_compatible=original_v;native._scaled_dot_product_attention=original_c;stats['restored']=True
