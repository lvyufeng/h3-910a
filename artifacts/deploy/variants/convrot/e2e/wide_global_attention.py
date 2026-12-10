"""C68: private query-tiled, visible-prefix-only FP16 QKV global attention.

Unlike a plain Half softmax/PV, form exp and denom in FP32, compute two FP32-
output cube products with signed Half limbs, recombine, divide in FP32. This is
NOT exact FP32 softmax/PV: test the measured reconstruction L1 error on EVERY
query row and compare the final output with the independent strict C65 oracle.

For 0<=e=exp(s-max)<=1: h=RN16(2^15 e), r=e-2^-15 h, l=RN16(2^27 r).
Drop scaled subnormal inputs explicitly rather than depending on a denorm mode.
For normalized h, |r|<=2^-11 e; even when h is dropped |r|<2^-29. Thus l
cannot overflow (nearest-even max |2^27 r|<=2^15). Away from the floor its
error <=2^-11 |r|. A discarded residual is <2^-41 in original units. e-h/S is
exact (Sterbenz, or h=0). Pointwise coefficient-error bound on a PV component:
(max|V|) * sum |r-l/2^27| / sum e. Does not bound QK/cube accumulation or exp.
No CPU GEMM/requantization, model hooks, tiled/local key approximation or build.
"""
from __future__ import annotations
import math,os,threading

H,N,L,D=56,12992,12990,128
Q_TILE=256
S1,S2=2.**15,2.**27
# Independent numerical contract on FP32 coefficient reconstruction for each row.
COEFF_L1_REL=2.**-20
PV_COEFF_ABS=.001

def need(ok,reason):
    if not ok:raise ValueError(reason)

def _mm(t,a,b):
    z=t.mm(a,b,out_dtype=t.float32);need(z.dtype==t.float32 and z.device==a.device and b.device==a.device and a.dtype==b.dtype==t.float16 and tuple(z.shape)==(a.shape[0],b.shape[1]),'missing wide cube result');return z

def limbs(t,e):
    """Convert only [0,1] FP32 exponentials; do not silently coerce negatives."""
    h=(e*S1).masked_fill(e<2.**-29,0.).half();r=e-h.float()*(1./S1)
    low0=r*S2;lo=low0.masked_fill(low0.abs()<2.**-14,0.).half()
    return h,lo,r-lo.float()*(1./S2)

def pv(t,e,v,mm):
    need(e.dtype==t.float32 and v.dtype==t.float16 and e.shape[1]==v.shape[0] and v.device==e.device,'PV contract')
    den=e.sum(1,keepdim=True,dtype=t.float32);hi,lo,err=limbs(t,e);ratio=(err.abs().sum(1,keepdim=True,dtype=t.float32)/den)*1.001
    # Prescale each WIDE product before adding. Final output converted once.
    numerator=(mm(t,hi,v)*(1./S1)).add_(mm(t,lo,v)*(1./S2));return numerator/den,ratio,den

def witness(t,dev,mm=_mm):
    # At scale 100*10*128 exceeds half range, and 1+2^-12 has more bits than half.
    fill=lambda m,n,v:t.full((m,n),v,dtype=t.float16,device=dev)
    need(bool((mm(t,fill(16,128,100),fill(128,16,10))==128000.).all()),'narrowed cube range')
    a,b=fill(16,128,0),fill(128,16,0);a[:,0]=1.;a[:,1]=2**-6;b[0,:]=1.;b[1,:]=2**-6
    need(bool((mm(t,a,b)==1.+2**-12).all()),'narrowed cube mantissa')
    # Identical high halves, opposite signed residuals and opposite large V.
    e=t.zeros((16,16),device=dev,dtype=t.float32);v=fill(16,16,0);e[:,0]=.5+2**-13;e[:,1]=.5-2**-13;v[0]=4096.;v[1]=-4096.
    y,ratio,den=pv(t,e,v,mm);need(bool((y==1.).all() and (den==1.).all() and (ratio==0.).all()),'PV cancelled or residual limb damaged')
    e.zero_();e[:,0]=1.;e[:,1]=2.**-31;v.zero_();v[1]=-32768.;y,ratio,den=pv(t,e,v,mm)
    need(bool((y==-(2.**-16)).all() and (ratio==0.).all()),'negative tiny weighted component lost');return dict(range=128000.,mantissa=1.+2**-12,cancellation=1.,negative_tiny=-(2.**-16))

def _runtime(t,auth):
    need(auth() is True and t.npu.current_device()==0 and t.npu.device_count()==1 and t.npu.get_device_name(0)=='Ascend910A' and t.is_inference_mode_enabled() and not t.distributed.is_initialized() and not t.is_autocast_enabled('npu') and t.npu.is_jit_compile_false() and not t.npu.matmul.allow_hf32 and not t.npu.conv.allow_hf32,'unadmitted wide-attention runtime')

def _indices(anchors):
    if anchors is None:return [(h,[(i,min(i+Q_TILE,N)) for i in range(0,N,Q_TILE)]) for h in range(H)]
    need(0<len(anchors)<=32 and len(set(anchors))==len(anchors) and all(type(h) is int and type(i) is int and 0<=h<H and 0<=i<N for h,i in anchors),'invalid sample set');heads=sorted(set(h for h,_ in anchors));return [(h,[(i,i+1) for k,i in anchors if k==h]) for h in heads]

def attention(t,q,k,v,*,n_pad,authorize,report,anchors=None):
    """Full NPU result [1,56,12992,128] or diagnostic rows [len(anchors),128].
    Requires validated runtime and C68 witnesses. No global cached inputs. Reports
    per-row budgets via batched extrema; guards checked before output is returned.
    """
    _runtime(t,authorize);dev=t.device('npu:0');need(n_pad==N-L and all(tuple(a.shape)==(1,H,N,D) and a.dtype==t.float16 and a.device==dev and a.is_contiguous() for a in (q,k,v)),'unsupported geometry/device/dtype')
    mode='full' if anchors is None else 'sample';out=t.empty_like(q) if anchors is None else t.empty((len(anchors),D),dtype=t.float16,device=dev);checks=[];calls=rows=0;report.update(mode=mode,keys=L,query_tile=Q_TILE,submitted_heads=0,completed=False)
    for h,ranges in _indices(anchors):
        need(authorize() is True,'expired at head');kk=k[0,h,:L].contiguous().T;vv=v[0,h,:L].contiguous();vmax=vv.float().abs().amax();rowstats=[]
        for i,j in ranges:
            # Pad only the *query* dimension to 16 aligned rows for sampled or
            # short-tail work. Never append masked keys or zero their logits.
            qs=q[0,h,i:j]*D**-.5;add=(-(j-i))%16
            if add:qs=t.nn.functional.pad(qs,(0,0,0,add));
            score=_mm(t,qs.contiguous(),kk);e=(score-score.amax(1,keepdim=True)).exp();del score
            y,ratio,den=pv(t,e,vv,_mm);del e;bound=ratio*vmax;z=y[:j-i].half()
            if anchors is None:out[0,h,i:j].copy_(z)
            else:out[anchors.index((h,i))].copy_(z[0])
            # Maximum over rowwise errors, including denominator and all-output
            # finite checks; no scalar D2H inside the query loop. Do not include
            # added synthetic queries in coverage or error summary.
            rowstats.append(t.stack((ratio[:j-i].amax(),bound[:j-i].amax(),den[:j-i].amin(),den[:j-i].amax(),z.float().abs().amax())))
            calls+=3;rows+=j-i
        s=t.stack(rowstats);checks.append(t.stack((s[:,0].amax(),s[:,1].amax(),s[:,2].amin(),s[:,3].amax(),s[:,4].amax())));report.update(submitted_heads=report['submitted_heads']+1,submitted_query_rows=rows,wide_mm_calls=calls)
    s=t.stack(checks);stats=t.stack((s[:,0].amax(),s[:,1].amax(),s[:,2].amin(),s[:,3].amax(),s[:,4].amax())).detach().cpu().tolist();ratio,bound,mind,maxd,maxz=stats;finite=all(math.isfinite(w) for w in stats);report['finite_summary']=finite
    if finite:report.update(max_row_coefficient_error_fraction=ratio,max_row_coefficient_component_bound=bound,min_denom=mind,max_denom=maxd,max_abs_fp16_output=maxz)
    need(finite and ratio<=COEFF_L1_REL and bound<=PV_COEFF_ABS and mind>=1.-1e-6 and maxd<=L*(1.+1e-6),'per-row coefficient/finite/denominator gate failed')
    need(rows==(H*N if anchors is None else len(anchors)),'query coverage');report['completed']=True;return out
