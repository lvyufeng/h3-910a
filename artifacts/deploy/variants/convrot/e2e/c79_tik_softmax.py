"""C79 private, shape-specialized TIK **source**, no compiler or device on import.

Only bound after verifying the exact installed C75 source identities on ts-58.
FP32 vcmax is unavailable on 910A. Obtain a bounded, Half-representable *shift*
from a temporary FP16 copy, never use that copy as scores. Subtract the widened
shift from each original FP32 QK dot, exp/denominator/rescaling stay FP32. A
FP16 copy of each exponential alone feeds the incumbent wide PV Cube. No C51
weights, first-layer offsets or precomputed row values appear in the object.
"""
from __future__ import annotations
import hashlib

BR,BC,M,D,L=64,112,12992,128,12990
LIMIT=16384
FWD_PIN='d01586c89520cca63cdd724f3ad6492291f46ae3ef7bf8606552b9bf80212252'


def changed_forward(source):
    """The staged source already accumulates QK in FP32 L0C. Select wide UB on
    both prefetched and final KV tiles. Leave V/PV accumulation, mask policy,
    indexing and final FP16 output type untouched. Private runtime binding
    supplies the new softmax; mi is FP32 so final LSE needs no redundant cast.
    """
    if hashlib.sha256(source).hexdigest()!=FWD_PIN:raise ValueError('unknown forward source')
    replacements=(
        (b'mi_ub = self.tik_instance.Tensor(FP16, (q_blk_h_aligned,), scope=UB, name="mi_ub")',b'mi_ub = self.tik_instance.Tensor(FP32, (q_blk_h_aligned,), scope=UB, name="mi_ub")',1),
        (b'Sij_ub_zN = self.tik_instance.Tensor(FP16, (self.Bc // 16, q_blk_h_aligned, 16)',b'Sij_ub_zN = self.tik_instance.Tensor(FP32, (self.Bc // 16, q_blk_h_aligned, 16)',1),
        (b'N1MN0_to_MN=False, workspace=Sij_ub_zN)',b'N1MN0_to_MN=False, precision_type=FP32, workspace=Sij_ub_zN)',2),
        (b'q_blk_h, self.actual_d, kv_blk_h, N1MN0_to_MN=False)',b'q_blk_h, self.actual_d, kv_blk_h, N1MN0_to_MN=False, precision_type=FP32)',1),
        (b'        # compute li\n        mi_ub_fp32 = self.tik_instance.Tensor(FP32, (m,), scope=UB, name="mi_ub_fp32")\n        self.tik_instance.h_cast(mi_ub_fp32, mi_ub, "none")',b'        # compute li; mi already FP32\n        mi_ub_fp32 = mi_ub',1))
    for a,b,n in replacements:
        if source.count(a)!=n:raise ValueError('unexpected forward method text')
        source=source.replace(a,b)
    return source


def wide_softmax(self,scores,li,mi,ki,drop_offset):
    """All state local to one attested, freshly built C79 instance. TIK-only."""
    from flash_attention.ops.flash_attention.constants import FP16,FP32,UB,L1
    t=self.tik_instance; n1,m,n0=map(int,scores.shape)
    if (n1,m,n0)!=(7,64,16) or scores.dtype!=FP32 or li.dtype!=FP32 or mi.dtype!=FP32 or self.has_drop_mask or self.has_attn_mask or self.has_alibi_mask or tuple((self.Br,self.Bc,self.last_Br,self.last_Bc))!=(BR,BC,BR,BC):raise ValueError('unexpected wide softmax operand/geometry')
    update=t.Tensor(FP32,(m,),scope=UB,name='c79_running_rescale')
    p=t.Tensor(FP16,(n1,m,n0),scope=L1,name='c79_p_l1')
    def tail(value):
        # N is exactly divisible by Bc. Only the very last two lanes in the
        # last key block are invalid. Scalar assignments avoid any dependence
        # on a uint64 mask's lane order between FP16 and FP32 vector engines.
        with t.if_scope(ki==M//BC-1):
            with t.for_range(0,m) as row:
                scores[n1-1,row,14].set_as(value);scores[n1-1,row,15].set_as(value)
    tail(-65504.0)
    with t.new_stmt_scope(disable_sync=False):
        tmp=t.Tensor(FP16,(n1,m,n0),scope=UB,name='c79_shift_estimate_only');fold=t.Tensor(FP16,(m,n0),scope=UB,name='c79_lanes');hmax=t.Tensor(FP16,(m,),scope=UB,name='c79_mh');fm=t.Tensor(FP32,(m,),scope=UB,name='c79_mf')
        t.h_cast(tmp.reshape((n1*m*n0,)),scores.reshape((n1*m*n0,)),'none')
        self.cont_data_mv_1_bust(dst=fold,src=tmp,burst=m)
        # Use the proven 910A explicit Half vmax on flat aligned operands.
        flat=tmp.reshape((n1*m*n0,));fv=fold.reshape((m*n0,))
        for g in range(1,n1):t.vec_max(128,fv,fv,flat[g*m*n0],m*n0//128,8,8,8)
        t.h_reduce_max(hmax,fold,1);t.h_cast(fm,hmax,'none')
        with t.if_scope(ki==0):self.cont_data_mv_1_bust(dst=mi,src=fm,burst=m//8)
        with t.else_scope():
            self.cont_data_mv_1_bust(dst=update,src=mi,burst=m//8);t.h_max(mi,mi,fm);t.h_sub(update,update,mi);t.h_exp(update,update)
    with t.new_stmt_scope(disable_sync=False):
        bm=t.Tensor(FP32,(m,16),scope=UB,name='c79_bcast');sc=t.Scalar(FP32,name='c79_mscalar')
        with t.for_range(0,m) as row:
            sc.set_as(mi[row]);t.h_duplicate(bm[row,:],sc)
        # Original FP32 L0C scores, NOT the Half shift-estimation buffer.
        flat=scores.reshape((n1*m*n0,));bx=bm.reshape((m*n0,))
        for g in range(n1):t.vec_sub(64,flat[g*m*n0],flat[g*m*n0],bx,m*n0//64,8,8,8)
        t.h_exp(flat,flat)
    tail(0.0)
    with t.new_stmt_scope(disable_sync=False):
        fold=t.Tensor(FP32,(m,n0),scope=UB,name='c79_massfold');lm=t.Tensor(FP32,(m,),scope=UB,name='c79_lm');self.cont_data_mv_1_bust(dst=fold,src=scores,burst=m*2);fv=fold.reshape((m*n0,));flat=scores.reshape((n1*m*n0,))
        for g in range(1,n1):t.vec_add(64,fv,fv,flat[g*m*n0],m*n0//64,8,8,8)
        t.h_reduce_sum(lm,fold,1)
        with t.if_scope(ki==0):self.cont_data_mv_1_bust(dst=li,src=lm,burst=m//8)
        with t.else_scope():t.h_mul(li,li,update);t.h_add(li,li,lm)
    with t.new_stmt_scope(disable_sync=False):
        ph=t.Tensor(FP16,(n1*m*n0,),scope=UB,name='c79_pv_operand');t.h_cast(ph,scores.reshape((n1*m*n0,)),'none');self.cont_data_mv_1_bust(dst=p,src=ph,burst=n1*m*n0//16)
    return p,li,mi,update
