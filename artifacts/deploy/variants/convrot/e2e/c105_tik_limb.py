"""C105 source generator. Imports neither TBE nor a device at import time.

The first Half maximum is only a pivot, not an upper bound. Recompute residuals
in FP32 and estimate their maximum with a second Half reduction. For certified
|s|<=16384 the first pivot is within 16 of the true max; rounding the largest
residual to Half has absolute error <1/32 even with truncation/FTZ. Widen it,
add it back to the pivot and add 1/16; binary32 errors here are <1/256. This
places the new local shift 0..1/8 ABOVE the true local maximum. Carry the
maximum of old and local shifts in FP32. The denominator and numerator use
this same origin; every exp operand stays <=0 and the largest weight seen
so far stays >=exp(-1/8). No score fed to exp is rounded to Half.
"""
from __future__ import annotations
import hashlib

if __package__: from . import c79_tik_softmax as old
else: import c79_tik_softmax as old

SOFT_SHA='39399eadc6148c450ec14e6409ddf884322b1163599a4bf2410accd0366f81b5'
BR,BC,D,L,N=64,112,128,12990,12992
KEY='b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_dual105'

def digest(b):return hashlib.sha256(b).hexdigest()
def replace(data,a,b):
    if data.count(a)!=1:raise ValueError('C105 source site is missing or ambiguous')
    return data.replace(a,b)


def forward_source(blob):
    src=old.changed_forward(blob)
    src=replace(src,b'        m = Pij_l1_zN.shape[1]',b'''        if not isinstance(Pij_l1_zN, tuple) or len(Pij_l1_zN) != 2:
            raise ValueError('C105 requires two independent limb operands')
        hi, lo = Pij_l1_zN
        m = hi.shape[1]
        if tuple(map(int, hi.shape)) != (7,64,16) or tuple(lo.shape)!=tuple(hi.shape):
            raise ValueError('unexpected PV tile')''')
    a=b'''            Oij_ub_zN = self.tik_ops_utils.mmad_compute(Pij_l1_zN, Vj_l1_zN, q_blk_h, kv_blk_h, self.actual_d,
                                                        N1MN0_to_MN=False, precision_type=FP32)'''
    b=b'''            Oij_ub_zN = self.tik_ops_utils.mmad_compute(hi, Vj_l1_zN, q_blk_h, kv_blk_h, self.actual_d,
                                                        N1MN0_to_MN=False, precision_type=FP32)
            of = Oij_ub_zN.reshape((64*128,))
            self.tik_instance.vmuls(64, of, of, 2.**-15, 128, 1, 1, 8, 8)
            with self.tik_instance.new_stmt_scope(disable_sync=False):
                ole = self.tik_ops_utils.mmad_compute(lo, Vj_l1_zN, q_blk_h, kv_blk_h, self.actual_d,
                                                      N1MN0_to_MN=False, precision_type=FP32)
                lf=ole.reshape((64*128,))
                self.tik_instance.vmuls(64, lf, lf, 2.**-26, 128, 1, 1, 8, 8)
                self.tik_instance.h_add(of, of, lf)'''
    return replace(src,a,b)

# Second Half reduction: all scores are still the ORIGINAL FP32 cube result
# (including exact invalid-key sentinel) when this runs. Each _real_ tile has
# at least 110 valid keys, so no sentinel can supply the max.
SHIFT=b'''        with t.new_stmt_scope(disable_sync=False):
            w=t.Tensor(FP32,(64,16),scope=UB,name='c105_pivot')
            d=t.Tensor(FP32,(64,16),scope=UB,name='c105_difference')
            sc=t.Scalar(FP32,name='c105_pivot_scalar')
            with t.for_range(0,m) as j:
                sc.set_as(fm[j]);t.h_duplicate(w[j,:],sc)
            for g in range(n1):
                t.h_sub(d,scores[g,:,:],w)
                t.h_cast(tmp[g,:,:],d,'none')
            self.cont_data_mv_1_bust(dst=fold,src=tmp,burst=m)
            for g in range(1,n1):t.vec_max(128,fv,fv,flat[g*m*n0],m*n0//128,8,8,8)
            t.h_reduce_max(hmax,fold,1)
            delta=t.Tensor(FP32,(m,),scope=UB,name='c105_delta')
            t.h_cast(delta,hmax,'none')
            t.h_add(fm,fm,delta)
            t.vadds(64,fm,fm,0.0625,1,1,1,8,8)
'''
# For |s|<=16384, pivot is at most ~16 away from true max even allowing
# truncation, delta is representable within <1/32 incl FTZ, FP32 add <1/256.
# 1/16 leaves an upper shift; max weight lies in [exp(-1/8),1]. For tiny e,
# explicitly drop scaled Half subnormals to avoid depending on denorm handling.
SPLIT=b'''    pl=t.Tensor(FP16,(n1,m,n0),scope=L1,name='c105_signed_low_l1')
    with t.new_stmt_scope(disable_sync=False):
        size=n1*m*n0;flat=scores.reshape((size,));tmp=t.Tensor(FP32,(size,),scope=UB,name='c105_scaled')
        hs=t.Tensor(FP16,(size,),scope=UB,name='c105_half');zero=t.Tensor(FP32,(64,),scope=UB,name='c105_zero');floor=t.Tensor(FP32,(64,),scope=UB,name='c105_floor');block=t.Tensor(FP32,(64,),scope=UB,name='c105_abs')
        t.vector_dup(64,zero,0.,1,1,8);t.vector_dup(64,floor,2.**-14,1,1,8)
        t.vmuls(64,tmp,flat,32768.,size//64,1,1,8,8)
        with t.for_range(0,size//64) as j:
            mask=t.vcmp_ge(64,tmp[j*64],floor,1,1)
            t.vsel(64,0,tmp[j*64],mask,tmp[j*64],zero,1,1,1,1,8,8,8)
        t.h_cast(hs,tmp,'none');self.cont_data_mv_1_bust(dst=p,src=hs,burst=size//16)
        t.h_cast(tmp,hs,'none');t.vmuls(64,tmp,tmp,2.**-15,size//64,1,1,8,8)
        t.h_sub(tmp,flat,tmp);t.vmuls(64,tmp,tmp,67108864.,size//64,1,1,8,8)
        with t.for_range(0,size//64) as j:
            t.vabs(64,block,tmp[j*64],1,1,1,8,8);mask=t.vcmp_ge(64,block,floor,1,1)
            t.vsel(64,0,tmp[j*64],mask,tmp[j*64],zero,1,1,1,1,8,8,8)
        t.h_cast(hs,tmp,'none');self.cont_data_mv_1_bust(dst=pl,src=hs,burst=size//16)
    return (p,pl),li,mi,update
'''

def softmax_source(blob):
    if digest(blob)!=SOFT_SHA:raise ValueError('changed original C79 softmax source')
    # Avoid importing/modifying the installed package or any live module here;
    # cold diagnostic privately imports only the new self-contained TIK method.
    src=blob[blob.index(b'def wide_softmax('):]
    src=replace(src,b'        with t.if_scope(ki==0):self.cont_data_mv_1_bust(dst=mi,src=fm,burst=m//8)',SHIFT+b'        with t.if_scope(ki==0):self.cont_data_mv_1_bust(dst=mi,src=fm,burst=m//8)')
    # The invalid-key sentinel minus pivot may be < -65504 when valid scores
    # are positive. It cannot win a maximum but do not half-cast it to Inf.
    src=replace(src,b"    with t.new_stmt_scope(disable_sync=False):\n        ph=t.Tensor(FP16,(n1*m*n0,),scope=UB,name='c79_pv_operand');t.h_cast(ph,scores.reshape((n1*m*n0,)),'none');self.cont_data_mv_1_bust(dst=p,src=ph,burst=n1*m*n0//16)\n    return p,li,mi,update\n",SPLIT)
    # Valid scores >=-16384; -32768 is strictly below all, residual >=-49152.
    src=replace(src,b'    tail(-65504.0)',b'    tail(-32768.0)')
    return b'BR,BC,M,D,L=64,112,12992,128,12990\n'+src


def footprint():
    # Explicit per-core layout conservative envelope; not compiler liveness.
    score=BR*BC*4;half=BR*BC*2;out=BR*D*4;headvec=BR*4
    return dict(score_fp32=score,each_p_l1=half,pv_hi_lo_ub=2*out,
        split_ub=score+score+half+3*64*4+3*headvec,
        pv_or_update_ub=score+3*out+BR*16*8+3*headvec,
        softmax_max_ub=score+half+BR*16*2+2*(BR*16*4)+4*headvec,
        l1_main_plus_prefetch=BR*D*2+out+2*half+3*BC*D*2,
        l0c_each=out,compiler_scratch_included=False)
