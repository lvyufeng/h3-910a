"""Actual condition projection + 2-layer token refiner on the private 910A.

Stock SGLang 0.5.23 (297e54fd105e974cdf401e5b4d20253a22c16f90):
python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py:491-504,
1299-1304,1359-1367,1434-1488,1551-1630,2268-2276,2564-2597. One real
bidirectional document, TP=1, NO RoPE, AdaLN, INT8 quantizer, sparse/causal
attention, text encoder or scheduler. C39 BF16 contract: FP32 arithmetic at
norm/SiLU, explicit BF16 roundings at matrix, activation and residual bounds.

For finite BF16 activations/weights a normal binary16 has ample significand
bits but a much smaller exponent range. Partition into disjoint binary exponent
bands, move each into normal FP16 by a common exact power of two, prove every
stored value survives the roundtrip, then use an admitted FP16->FP32 cube GEMM.
There is no half-output linear, approximate requantization or host GEMM. Binned
FP32 accumulation order and TBE FP16 attention are not bit-equivalence proofs
for CUDA. Refuse nonfinite/range/transport violations; never fall back to CPU.
This is a callable diagnostic, not an independently authorized launcher.
"""
from __future__ import annotations
import hashlib
import inspect
import math
import os
from pathlib import Path
import time
import warnings

if __package__:
    from . import block_projections as bp, activation_lane as lane, dit_io as io
else:
    import block_projections as bp, activation_lane as lane, dit_io as io

H,D,NH,F,IN=5376,128,56,14336,5120
EPS=1.e-5
TILE=1024
FA_SHA='937671efa50e20ce57c94477946d89e69b6c5e82d905ba41e5d5a203508853f1'


def need(ok,why):
    if not ok:raise ValueError(why)


def schema():
    s={'condition_proj.weight':(H,IN),'condition_proj.bias':(H,), 'token_refiner.final_norm.weight':(H,)}
    for i in range(2):
        for name,size in [('norm1',(H,)),('norm2',(H,)),('attn.q_norm',(D,)),('attn.k_norm',(D,)),('attn.qkv_proj',(3*NH*D,H)),('attn.out_proj',(H,NH*D)),('mlp.fc1',(2*F,H)),('mlp.fc2',(H,F))]:
            s[f'token_refiner.blocks.{i}.{name}.weight']=size
    return s


def check_schema(table):
    expected=schema();actual={k for k in table if k.startswith(('token_refiner.','condition_proj.'))};need(actual==set(expected),'unexpected/missing fields for real BF16 refiner')
    for name,shape in expected.items():
        d=table[name];need(d['dtype']=='BF16' and tuple(d['shape'])==shape and d['begin']>=8+bp.pins.HEADER_SIZE and d['end']<=bp.pins.FILE_SIZE and d['end']-d['begin']==2*math.prod(shape),'bad refiner bind: '+name)
    return expected


def _bf(t,x):return lane._bf16_rne(t,x.contiguous(),False)


def _finite(t,x,msg):need(bool(t.isfinite(x).all()),msg)


def _bands(t,x):
    """Disjoint scaled normal FP16 parts. At most four populated bands per tensor.
    Use exact roundtrip and full reconstruction, not a range heuristic alone.
    Exponents outside the representable scale policy are refused explicitly.
    """
    need(x.dtype==t.float32 and x.ndim==2 and x.numel()>0,'FP32 matrix required'); _finite(t,x,'nonfinite matrix operand')
    rem=x;parts=[]
    for _ in range(4):
        peak=float(rem.abs().reshape(-1).amax(0).item());need(math.isfinite(peak),'invalid matrix peak')
        if peak==0:break
        shift=math.frexp(peak)[1]-13;need(-110<=shift<=110,'unadmitted operand exponent')
        scale=2.**shift; use=rem.abs()>=(2.**(-14+shift)); zero=t.zeros((),device=x.device,dtype=t.float32);part=t.where(use,rem,zero)
        fp16=(part*(1./scale)).to(t.float16).contiguous();need(t.equal(fp16.float()*scale,part),'FP16 transport changed BF16 value')
        parts.append((fp16,shift));rem=t.where(use,zero,rem)
    need(float(rem.abs().reshape(-1).amax(0).item())==0,'too many exponent bands');return parts


def _part_product(t,xp,wp,m,n,prototype,mm):
    result=None
    for ax,ex in xp:
        for aw,ew in wp:
            scale_exp=ex+ew;need(-126<=scale_exp<=126,'unadmitted product exponent')
            partial=mm(ax,aw.t());need(partial.dtype==t.float32 and partial.device==prototype.device and partial.shape==(m,n),'wide cube GEMM returned wrong ABI')
            if scale_exp:partial.mul_(2.**scale_exp)
            if result is None:result=partial
            else:result.add_(partial)
    return prototype.new_zeros((m,n)) if result is None else result


def _cube_proof(t,dev):
    # A narrow result would saturate at 65504. Second witness discriminates
    # genuine wide accumulation from a rounded-half result *within* half range.
    def fill(m,n,value):return t.full((m,n),value,dtype=t.float16,device=dev)
    y=t.mm(fill(16,128,100),fill(128,32,10),out_dtype=t.float32);need(y.dtype==t.float32 and bool((y==128000.).all()),'lost wide cube range')
    a=fill(16,128,0.);b=fill(128,16,0.);a[:,0]=1.;a[:,1]=2.**-6;b[0,:]=1.;b[1,:]=2.**-6
    z=t.mm(a,b,out_dtype=t.float32);need(z.dtype==t.float32 and bool((z==(1.+2.**-12)).all()),'lost wide cube mantissa')
    return {'range':128000.,'fractional_witness':1.+2.**-12}


def _rms(t,x,w):return _bf(t,(x*t.rsqrt(x.square().mean(-1,keepdim=True)+EPS))*w)


def _swiglu(t,fc1):
    gate,up=fc1.chunk(2,-1);return _bf(t,_bf(t,gate/(1.+t.exp(-gate)))*up)


def _stage(t,x):
    _finite(t,x,'nonfinite station');word=lane.word_store(t,x.contiguous());return {'shape':list(x.shape),'bf16_words_sha256':hashlib.sha256(word.cpu().contiguous().numpy().tobytes()).hexdigest()}


class _Weights:
    def __init__(self,t,ck,authorize,r):
        self.t=t;self.fd,self.table=ck;self.auth=authorize;self.report=r;self.dev=t.device('npu:0')
        st=os.fstat(self.fd);bp.pins._check_file(st);self.stamp=bp.rq._file_stamp(st)
        # Already fully hashed by trusted_checkpoint; repeat ONLY pinned header,
        # guarding against arbitrary table substitutions on a real descriptor.
        hdr,offset,_=bp.rq.read_header(self.fd,st.st_size,expected_length=bp.pins.HEADER_SIZE,expected_sha=bp.pins.HEADER_SHA);rebuilt=bp.rq.tensor_table(hdr,offset,st.st_size);need(rebuilt==self.table,'trusted checkpoint table mismatch'); self.expected=check_schema(rebuilt)
        r['tensors']={};r['linear_gates']={};r['stations']={}
    def gate(self):
        io._guard(self.auth);need(bp.rq._file_stamp(os.fstat(self.fd))==self.stamp,'checkpoint identity drift')
    def _read(self,name,i,e,hasher):
        self.gate();m=self.table[name];shape=self.expected[name];cols=math.prod(shape[1:]);raw=bp.rq.read_range(self.fd,{'begin':m['begin']+2*i*cols,'end':m['begin']+2*e*cols});hasher.update(raw)
        st=self.t.frombuffer(bytearray(raw),dtype=self.t.int16).view((e-i,)+shape[1:]).to(self.dev);return io._expand_words(self.t,st)
    def _done(self,name,h):
        self.report['tensors'][name]={'file_dtype':'BF16','shape':list(self.expected[name]),'bytes':math.prod(self.expected[name])*2,'observed_sha256':h.hexdigest()}
    def vector(self,name):
        sh=self.expected[name];need(len(sh)==1,'not vector');h=hashlib.sha256();v=self._read(name,0,sh[0],h);self._done(name,h);_finite(self.t,v,'bad norm/bias');return v
    def linear(self,name,x):
        t=self.t;wname=name+'.weight';n,k=self.expected[wname];m=x.shape[0];need(x.shape==(m,k) and x.dtype==t.float32 and x.device==self.dev and 0<m<=1024,'refiner linear interface')
        # `x` is always already BF16-rounded, either at entry or a model boundary.
        xp=_bands(t,x);out=x.new_empty((m,n));bias=self.vector(name+'.bias') if name+'.bias' in self.expected else None
        h=hashlib.sha256();g=self.report['linear_gates'][name]={'input_bands':len(xp),'weight_bands_max':0,'wide_mm_calls':0,'checked_scalars':[]}
        for i in range(0,n,TILE):
            e=min(i+TILE,n);w=self._read(wname,i,e,h);wp=_bands(t,w);g['weight_bands_max']=max(len(wp),g['weight_bands_max']);g['wide_mm_calls']+=len(wp)*len(xp)
            y=_part_product(t,xp,wp,m,e-i,x,lambda a,b:t.mm(a,b,out_dtype=t.float32))
            if bias is not None:y.add_(bias[i:e]);
            _finite(t,y,'wide GEMM overflow');rounded=_bf(t,y);out[:,i:e].copy_(rounded)
            if i==0 or e==n:
                # Independent on-device FP32 vmul/reduce dot. A few scalars,
                # not fallback GEMM. Conditioned bound at a sampled coordinate
                # is a diagnostic, NOT equality of every CUDA output word.
                row,col=(0,0) if i==0 else (m-1,e-i-1);prod=x[row]*w[col];ref=prod.sum(dtype=t.float32);biasv=0. if bias is None else bias[i+col];ref=ref+biasv
                abs_sum=float((prod.abs().sum(dtype=t.float32)+abs(biasv)).item());err=abs(float((y[row,col]-ref).item()));bound=max(1.e-8,2.e-5*abs_sum)
                item={'row':row,'column':i+col,'f32_abs_error':err,'conditioned_bound':bound,'ref_bf16_word_match':bool(_bf(t,ref.reshape(1))[0]==rounded[row,col])};g['checked_scalars'].append(item);need(math.isfinite(err) and err<=bound,'real dot reference bound failed')
            del w,wp,y,rounded
        self._done(wname,h);return out


def _attention(t,q,k,v,attention,g):
    # q,k,v [M,56,D] expanded BF16. TBE works on half. Record conversion
    # differences, reject nonfinite/saturation; do not relabel TBE as BF16 FA.
    m,heads,d=q.shape;n=((m+15)//16)*16;args=[]
    for key,x in zip(('q','k','v'),(q,k,v)):
        half=x.to(t.float16);_finite(t,half,'FA operand overflow');peak=float(x.abs().reshape(-1).amax(0).item());need(peak<=65504.,'FA operand outside half range');delta=(half.float()-x).abs();g[key+'_max_cast_error']=float(delta.reshape(-1).amax(0).item());g[key+'_cast_changed']=int((delta!=0).sum().item())
        plane=half.transpose(0,1).unsqueeze(0).contiguous();plane=t.nn.functional.pad(plane,(0,0,0,n-m)) if n>m else plane;args.append(plane.contiguous())
    out=attention(*args,n_pad=n-m);need(out.shape==(1,heads,n,d) and out.dtype==t.float16,'wrong FA output');_finite(t,out,'nonfinite attention output')
    if n>m:
        # A poisoned padded key/value must not affect any live attenuation row.
        k2=args[1].clone();v2=args[2].clone();k2[:,:,m:,:].fill_(11.);v2[:,:,m:,:].fill_(-17.);again=attention(args[0],k2,v2,n_pad=n-m)
        need(t.equal(out[:,:,:m].contiguous().view(t.int16),again[:,:,:m].contiguous().view(t.int16)),'refiner mask-tail leakage');g['poisoned_tail_exact']=True
    g.update(live=m,padded=n,extra_keys=n-m);return _bf(t,out[0,:,:m].transpose(0,1).contiguous().reshape(m,heads*d).float())


def _check_attention(attention):
    file=inspect.getsourcefile(attention);need(file and attention.__name__=='flash_attention_910a' and Path(file).resolve()==Path.cwd()/'fa910a.py' and bp.digest(bp.common.read_small(Path(file),bp.common.SOURCE_LIMIT,private=True))==FA_SHA,'must use staged accepted FA on private target')


def refine(torch,ck,prompt_rows,*,authorize,attention,report,diagnostic=True):
    """Same fully verified (fd,table) as C37. FA previously configured in the
    private run root. Return [M,5376] expanded BF16 on the one admitted NPU.
    report is a dedicated mutable sub-dict; it gets scalar errors and digests,
    NEVER stored prompt/weight/activation tensors. Caller labels input origin.
    """
    t=torch; io._guard(authorize)
    need(diagnostic is True and t.is_inference_mode_enabled(),'requires private diagnostic inference mode');bp._runtime_guard(t);_check_attention(attention);dev=t.device('npu:0');x=prompt_rows
    need(x.device==dev and x.ndim==2 and 0<x.shape[0]<=1024 and x.shape[1]==IN and x.dtype in (t.float32,t.float16,t.int16) and x.is_contiguous() and not x.requires_grad,'expected live [1..1024,5120] device input; int16 means BF16 words');_finite(t,x,'bad refiner rows') if x.dtype!=t.int16 else None
    report.update(completed=False,phase='load_real_weights',source_sha256=io.MODEL_SRC,artifact_sha256=bp.FULL_SHA,header_sha256=bp.pins.HEADER_SHA,input_dtype=str(x.dtype),rows=x.shape[0],precision='power-of-two exact FP16 operand transport, FP32 GEMM output; explicit BF16 boundaries; accepted TBE FP16 noncausal attention only; not CUDA parity',cuda_compared=False,production_admitted=False)
    w=_Weights(t,ck,authorize,report);report['wide_mm_witness']=_cube_proof(t,dev);start=time.perf_counter();x=io._expand_words(t,x) if x.dtype==t.int16 else _bf(t,x.float());report['stations']['qwen_rows_as_bf16']=_stage(t,x)
    with warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        report['phase']='condition_proj';x=w.linear('condition_proj',x);report['stations']['condition_projection']=_stage(t,x)
        for i in range(2):
            w.gate();report['phase']=f'refiner_block_{i}';base=f'token_refiner.blocks.{i}.';m=x.shape[0];norm=_rms(t,x,w.vector(base+'norm1.weight'));q,k,v=w.linear(base+'attn.qkv_proj',norm).view(m,3,NH,D).unbind(1)
            q=_rms(t,q,w.vector(base+'attn.q_norm.weight'));k=_rms(t,k,w.vector(base+'attn.k_norm.weight'));ag=report.setdefault('attention_gates',{}).setdefault(str(i),{});out=_attention(t,q,k,v,attention,ag)
            x=_bf(t,x+w.linear(base+'attn.out_proj',out));report['stations'][f'{i}_attn_residual']=_stage(t,x)
            norm=_rms(t,x,w.vector(base+'norm2.weight'));fc1=w.linear(base+'mlp.fc1',norm);act=_swiglu(t,fc1);x=_bf(t,x+w.linear(base+'mlp.fc2',act));report['stations'][f'{i}_ffn_residual']=_stage(t,x)
        final=_rms(t,x,w.vector('token_refiner.final_norm.weight'));report['stations']['refined']=_stage(t,final)
    w.gate();need(set(report['tensors'])==set(w.expected) and len(report['linear_gates'])==9,'incomplete real refiner coverage');report.update(completed=True,phase='refiner_complete',wall_including_weight_reads_audits_s=time.perf_counter()-start);return final


def diagnose(torch,ck,authorize,attention,report,rows=734):
    """C54 candidate: deterministic synthetic upstream rows; NOT Qwen output.
    Independent C49 presentation length only, not caption or token semantics.
    """
    io._guard(authorize);bp._runtime_guard(torch);need(type(rows) is int and rows==734,'fixed C54 synthetic rows');g=torch.Generator(device='cpu').manual_seed(541017);x=torch.randn((rows,IN),dtype=torch.float32,generator=g,device='cpu').to('npu:0');report.update(input_source='deterministic synthetic Qwen-width noise, no encoder inference',full_clip=False,denoiser_forwards=0);return refine(torch,ck,x,authorize=authorize,attention=attention,report=report)
