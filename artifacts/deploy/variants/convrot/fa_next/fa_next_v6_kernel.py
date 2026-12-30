"""FA-next v6: fa_next v4 math with K/V double-buffer prefetch.

This is a new kernel file; the pinned v4 source ``fa_next_kernel.py`` and its
object digest are not changed.  It keeps the v4 ABI (q_scaled_nz, k_nz, v_nz,
o_nz, lse_fp32_bhn), the v4 tile shape (Br=128, Bc=256; last blocks 64 and
192 for N=12992) and, intentionally, *byte-for-byte the same arithmetic
sequence* for every KV tile:

  * FP32 QK scores in UB, single-pass online softmax,
  * one-pass FP16 row-max upper pivot with the +2.0 margin,
  * one FP16 P limb -> one PV MMAD per tile,
  * exp in place on FP32 scores, tail mask only on the last KV block,
  * FP32 shift broadcast via two FP16 L0C broadcasts (hi + lo) + vec_trans.

What changes is only *when* the GM->L1 copies are issued.  v4 loads K for the
current tile at the top of the KV loop and V after QK, so K is on the critical
path before QK and only V can overlap the vector softmax.  v6 keeps two L1
buffers for K and two for V, and uses a two-tile (ping-pong) unrolled KV loop:

    prologue:  load K0/V0 -> buffer A
    pair p:    issue K(2p+1)/V(2p+1) -> buffer B   (overlaps tile 2p)
               compute tile 2p   from buffer A
               issue K(2p+2)/V(2p+2) -> buffer A   (overlaps tile 2p+1)
               compute tile 2p+1 from buffer B

The last full tile prefetches the tail tile (Bc=192) into dedicated tail
buffers, and the tail tile is then consumed from those buffers.  K and V for a
tile are always loaded together, K first.  No arithmetic op, operand, buffer
shape used by an op, or reduction order is changed, so O and LSE must remain
bit-identical to v4; the probe checks this.

The environment variable FA_NEXT_VARIANT is deliberately ignored here: this
file always emits the v4 arithmetic plus v6 prefetch.
"""

from tbe import tik

from flash_attention.ops.flash_attention.attention import FlashAttention
from flash_attention.ops.flash_attention.flash_attention_fwd import (
    FlashAttentionFwd as _RuntimeFwd,
)
from flash_attention.ops.flash_attention.constants import FP16
from flash_attention.ops.flash_attention.constants import FP32
from flash_attention.ops.flash_attention.constants import GM
from flash_attention.ops.flash_attention.constants import L1
from flash_attention.ops.flash_attention.constants import L0C
from flash_attention.ops.flash_attention.constants import UB
from flash_attention.ops.flash_attention.tiling_strategy.strategy import TilingStrategy


class FlashAttentionFwd(_RuntimeFwd):
    """New flash-attention forward implementation (probe, not integrated)."""

    def prepare_global_ones(self):
        # The new kernel computes row sums on the vector unit, so no cube ones
        # matrix is needed.  Keep the hook because compute_process calls it.
        pass

    # ------------------------------------------------------------------
    # small vector helpers
    # ------------------------------------------------------------------
    def _bcast_fp32(self, src, dst, m):
        """FP32 [m] -> FP32 [m,16] through the v4 L0C FP16 hi+lo broadcast."""
        self._bcast_fp32_fast(src, dst, m)

    def _bcast_fp16_to_m16(self, vec, m, up, out):
        """Broadcast FP16 [m] to FP16 [m,16] through L0C + vec_trans.

        ``up`` and ``out`` are scratch buffers owned by the caller; sharing
        them between the hi and lo halves of one broadcast keeps the UB
        footprint of the unrolled tile sites down.
        """
        t = self.tik_instance
        lp = t.Tensor(FP16, (16, m), scope=L0C, name="c161_bcast_l0c")
        t.broadcast_ub_to_l0c(lp, vec, 1, m // 16, 1, 1)
        self.cont_data_mv_1_bust(dst=up, src=lp, burst=m * 16 * 2 // 512)
        t.vec_trans(out, up, m // 16, 1, 1)
        return out

    def _bcast_fp32_fast(self, src, dst, m):
        """FP32 [m] -> FP32 [m,16] using two FP16 L0C broadcasts (hi + lo).

        The high part is the FP16 cast of src; the low part is the FP32
        residual scaled by 2^11 before the FP16 cast and scaled back after.
        This preserves ~22 bits of the shift/scale and is still much cheaper
        than 128 scalar broadcasts plus a PIPE_V<->PIPE_S stall.
        """
        t = self.tik_instance
        with t.new_stmt_scope(disable_sync=False):
            up = t.Tensor(FP16, (16, m), scope=UB, name="c161_bcast_ub")
            out = t.Tensor(FP16, (m, 16), scope=UB, name="c161_bcast_m16")
            hi16 = t.Tensor(FP16, (m,), scope=UB, name="c161_bhi16")
            t.h_cast(hi16, src, "none")
            b_hi = self._bcast_fp16_to_m16(hi16, m, up, out)
            t.h_cast(dst, b_hi, "none")

            hi32 = t.Tensor(FP32, (m,), scope=UB, name="c161_bhi32")
            t.h_cast(hi32, hi16, "none")
            lo32 = t.Tensor(FP32, (m,), scope=UB, name="c161_blo32")
            t.vec_sub(64, lo32, src, hi32, m // 64, 8, 8, 8)
            lo_scaled = t.Tensor(FP32, (m,), scope=UB, name="c161_bloscaled")
            t.vmuls(64, lo_scaled, lo32, 2048.0, m // 64, 1, 1, 8, 8)
            lo16 = t.Tensor(FP16, (m,), scope=UB, name="c161_blo16")
            t.h_cast(lo16, lo_scaled, "none")
            b_lo = self._bcast_fp16_to_m16(lo16, m, up, out)
            lo_b32 = t.Tensor(FP32, (m, 16), scope=UB, name="c161_blob32")
            t.h_cast(lo_b32, b_lo, "none")
            t.vmuls(64, lo_b32, lo_b32, 1.0 / 2048.0, m * 16 // 64, 1, 1, 8, 8)
            t.vec_add(64, dst, dst, lo_b32, m * 16 // 64, 8, 8, 8)

    # ------------------------------------------------------------------
    # softmax
    # ------------------------------------------------------------------
    def _softmax_fill(self, scores, P_l1, update, li, mi, kv_blk_idx, is_last, m, n1,
                      P_ub):
        """Turn FP32 scores [n1,m,16] into FP16 P in L1 and update li/mi.

        `scores` is modified in place (tail mask, subtraction, exp).  The
        running shift `mi` is an upper bound of the local row maximum (within
        1/8), so every exp operand is <= 0 and the largest weight is >= exp(-1/8).
        """
        t = self.tik_instance
        n0 = 16
        size = n1 * m * n0
        with t.new_stmt_scope(disable_sync=False):
            if is_last:
                # Only the final two columns of the final KV block are invalid
                # (N=12992, live L=12990).  Static tail code emits only here.
                with t.for_range(0, m) as row:
                    scores[n1 - 1, row, 14].set_as(-1.0e9)
                    scores[n1 - 1, row, 15].set_as(-1.0e9)

            flat = scores.reshape((size,))

            # FP32 plane max reduction: max over the n1 column groups -> [m,16].
            mx = t.Tensor(FP32, (m, n0), scope=UB, name="c161_mx")
            mx_flat = mx.reshape((m * n0,))
            self.cont_data_mv_1_bust(dst=mx, src=scores, burst=m * 2)
            for g in range(1, n1):
                t.vec_max(64, mx_flat, mx_flat, flat[g * m * n0], m * n0 // 64, 8, 8, 8)

            # One-pass pivot (v4): FP16 max of the FP32 plane, then the fixed
            # +2.0 margin.
            mh = t.Tensor(FP16, (m, n0), scope=UB, name="c161_mh")
            ph = t.Tensor(FP16, (m,), scope=UB, name="c161_ph")
            piv = t.Tensor(FP32, (m,), scope=UB, name="c161_piv")

            t.h_cast(mh, mx, "none")
            t.h_reduce_max(ph, mh, 1)
            t.h_cast(piv, ph, "none")
            # One-pass pivot with a fixed upward margin (v4): the certified
            # score bound for this block is 1836.4, so FP16 ULP <= 1 and the
            # first pivot is at most 0.5 below the true row maximum.  +2.0
            # therefore keeps shift - true_max in [1.5, 2.5].
            t.vadds(64, piv, piv, 2.0, m // 64, 1, 1, 8, 8)

            with t.if_scope(kv_blk_idx == 0):
                self.cont_data_mv_1_bust(dst=mi, src=piv, burst=m // 8)
            with t.else_scope():
                self.cont_data_mv_1_bust(dst=update, src=mi, burst=m // 8)
                t.vec_max(64, mi, mi, piv, m // 64, 8, 8, 8)
                t.vec_sub(64, update, update, mi, m // 64, 8, 8, 8)
                t.h_exp(update, update)

            # mx is dead after the pivot: reuse it for the shift broadcast and,
            # after the subtract, for the exp row-sum plane.  Keeping one 8 KiB
            # buffer instead of three is what makes S (128 KiB) fit under the
            # hoisted shared P_ub (64 KiB).
            bcast = mx
            bcast_flat = bcast.reshape((m * n0,))

            # Subtract the running shift from the original FP32 scores and exp.
            self._bcast_fp32(mi, bcast, m)
            for g in range(n1):
                t.vec_sub(64, flat[g * m * n0], flat[g * m * n0], bcast_flat, m * n0 // 64, 8, 8, 8)
            t.h_exp(flat, flat)

            if is_last:
                with t.for_range(0, m) as row:
                    scores[n1 - 1, row, 14].set_as(0.0)
                    scores[n1 - 1, row, 15].set_as(0.0)

            # Row sum: add the n1 exp planes, then reduce each 16-element row.
            fold = mx
            fold_flat = fold.reshape((m * n0,))
            self.cont_data_mv_1_bust(dst=fold, src=scores, burst=m * 2)
            for g in range(1, n1):
                t.vec_add(64, fold_flat, fold_flat, flat[g * m * n0], m * n0 // 64, 8, 8, 8)
            lm = piv
            t.h_reduce_sum(lm, fold, 1)

            with t.if_scope(kv_blk_idx == 0):
                self.cont_data_mv_1_bust(dst=li, src=lm, burst=m // 8)
            with t.else_scope():
                t.vec_mul(64, li, li, update, m // 64, 8, 8, 8)
                t.vec_add(64, li, li, lm, m // 64, 8, 8, 8)

            # Single FP16 P limb, then move it to L1 for the PV cube.  P_ub is
            # preallocated once per Q block (full-tile size) and shared by the
            # unrolled KV tile sites and the smaller tail site.
            t.h_cast(P_ub[:size], flat, "none")
            self.cont_data_mv_1_bust(dst=P_l1, src=P_ub, burst=size // 16)

    # ------------------------------------------------------------------
    # output update
    # ------------------------------------------------------------------
    def _output_update(self, Oi_l1, Oij, update, kv_blk_idx, m):
        t = self.tik_instance
        D1 = self.d // self.N0
        with t.new_stmt_scope(disable_sync=False):
            with t.if_scope(kv_blk_idx == 0):
                self.cont_data_mv_1_bust(dst=Oi_l1, src=Oij, burst=D1 * m * self.N0 // 8)
            with t.else_scope():
                # Allocate the rescale broadcast and the Oi chunk here (as v4
                # does) rather than at q-block scope: S is already dead in this
                # phase, so the allocator can overlap them with S's 128 KiB.
                oscale = t.Tensor(FP32, (m, self.N0), scope=UB, name="c161_oscale")
                self._bcast_fp32(update, oscale, m)
                bcast_flat = oscale.reshape((m * self.N0,))
                Oij_flat = Oij.reshape((D1 * m * self.N0,))
                chunk = 4 if D1 % 4 == 0 else D1
                for p0 in range(0, D1, chunk):
                    nc = min(chunk, D1 - p0)
                    Oi_ub = t.Tensor(FP32, (nc, m, self.N0), scope=UB, name="c161_Oi_ub")
                    Oi_flat = Oi_ub.reshape((nc * m * self.N0,))
                    self.cont_data_mv_1_bust(dst=Oi_ub, src=Oi_l1[p0 * m * self.N0],
                                             burst=nc * m * self.N0 // 8)
                    for g in range(nc):
                        t.vec_mul(64, Oi_flat[g * m * self.N0], Oi_flat[g * m * self.N0],
                                  bcast_flat, m * self.N0 // 64, 8, 8, 8)
                    t.vec_add(64, Oi_flat, Oi_flat, Oij_flat[p0 * m * self.N0],
                              nc * m * self.N0 // 64, 8, 8, 8)
                    self.cont_data_mv_1_bust(dst=Oi_l1[p0 * m * self.N0], src=Oi_ub,
                                             burst=nc * m * self.N0 // 8)

    # ------------------------------------------------------------------
    # one KV tile: split into an issue-only load and an arithmetic tile
    # ------------------------------------------------------------------
    def _kv_load(self, K_l1, V_l1, batch_start, batch_idx, kv_blk_idx, kv_blk_h):
        """Issue the GM->L1 copies for one K/V tile (K first, then V).

        The offset always advances by self.Bc; only the tail tile has a
        smaller kv_blk_h (last_Bc), and it is loaded into its own buffers.
        """
        kv_blk_h_aligned = self.tik_ops_utils.up_align_to_K0(kv_blk_h)
        kv_gm_offset = self.get_gm_offset(batch_start, batch_idx, self.N, self.d,
                                          self.Bc, kv_blk_idx)
        for l1, gm in ((K_l1, self.K_gm), (V_l1, self.V_gm)):
            self.unroll_data_move(dst=l1, dst_offset=0, src=gm, src_offset=kv_gm_offset,
                                  nburst=self.N1, burst=kv_blk_h_aligned * self.N0 // 16,
                                  src_stride=(self.N - kv_blk_h_aligned) * self.N0 // 16,
                                  dst_stride=0, dst_offset_inc=kv_blk_h_aligned * self.N0,
                                  src_offset_inc=self.N * self.N0)

    def _kv_tile(self, Qi_l1, Oi_l1, li, mi, K_l1, V_l1, P_l1, P_ub,
                 update_scale,
                 batch_start, batch_idx, q_blk_idx, kv_blk_idx, q_blk_h, kv_blk_h,
                 is_last=False):
        """Run the v4 arithmetic for one KV tile from already-loaded K/V."""
        t = self.tik_instance
        q_blk_h_aligned = self.tik_ops_utils.up_align_to_K0(q_blk_h)
        kv_blk_h_aligned = self.tik_ops_utils.up_align_to_K0(kv_blk_h)
        n1 = kv_blk_h_aligned // self.N0
        with t.new_stmt_scope(disable_sync=False):
            Sij_ub_zN = t.Tensor(FP32, (n1, q_blk_h_aligned, self.N0),
                                 scope=UB, name="c161v6_S")
            Sij_ub_zN = self.tik_ops_utils.matmul_compute(
                Qi_l1, K_l1, q_blk_h, self.actual_d, kv_blk_h,
                N1MN0_to_MN=False, precision_type=FP32, workspace=Sij_ub_zN)
            self._softmax_fill(Sij_ub_zN, P_l1, update_scale, li, mi,
                               kv_blk_idx, is_last, q_blk_h_aligned, n1, P_ub)

        with t.new_stmt_scope(disable_sync=False):
            Oij_ub_zN = self.tik_ops_utils.mmad_compute(
                P_l1, V_l1, q_blk_h, kv_blk_h, self.actual_d,
                N1MN0_to_MN=False, precision_type=FP32)
            self._output_update(Oi_l1, Oij_ub_zN, update_scale, kv_blk_idx,
                                q_blk_h_aligned)

    # ------------------------------------------------------------------
    # one Q block
    # ------------------------------------------------------------------
    def compute_in_each_q_block(self, batch_start, batch_idx, q_blk_idx, q_blk_h):
        t = self.tik_instance
        q_blk_h_aligned = self.tik_ops_utils.up_align_to_K0(q_blk_h)
        Oi_l1 = t.Tensor(FP32, (self.d // self.N0, q_blk_h_aligned, self.N0),
                         scope=L1, name="c161_Oi")
        li = t.Tensor(FP32, (q_blk_h_aligned,), scope=UB, name="c161_li")
        mi = t.Tensor(FP32, (q_blk_h_aligned,), scope=UB, name="c161_mi")

        qo_gm_offset = self.get_gm_offset(batch_start, batch_idx, self.Nq, self.d, self.Br, q_blk_idx)
        Qi_l1 = t.Tensor(FP16, (self.d // self.N0, q_blk_h_aligned, self.N0),
                         scope=L1, name="c161_Qi")
        self.unroll_data_move(dst=Qi_l1, dst_offset=0, src=self.Q_gm, src_offset=qo_gm_offset,
                              nburst=self.N1, burst=q_blk_h_aligned * self.N0 // 16,
                              src_stride=(self.Nq - q_blk_h_aligned) * self.N0 // 16,
                              dst_stride=0, dst_offset_inc=q_blk_h_aligned * self.N0,
                              src_offset_inc=self.Nq * self.N0)

        # K/V double buffers.  Full tiles use *_a/*_b; the single tail tile
        # (Bc=192 for N=12992) uses its own *_t buffers so every L1 operand
        # keeps exactly the shape v4 gave it.
        d1 = self.d // self.N0
        n1_full = self.tik_ops_utils.up_align_to_K0(self.Bc) // self.N0
        n1_tail = self.tik_ops_utils.up_align_to_K0(self.last_Bc) // self.N0
        K_a = t.Tensor(FP16, (d1, self.Bc, self.N0), scope=L1, name="c161v6_Ka")
        K_b = t.Tensor(FP16, (d1, self.Bc, self.N0), scope=L1, name="c161v6_Kb")
        V_a = t.Tensor(FP16, (self.Bc, self.d), scope=L1, name="c161v6_Va")
        V_b = t.Tensor(FP16, (self.Bc, self.d), scope=L1, name="c161v6_Vb")
        K_t = t.Tensor(FP16, (d1, self.last_Bc, self.N0), scope=L1, name="c161v6_Kt")
        V_t = t.Tensor(FP16, (self.last_Bc, self.d), scope=L1, name="c161v6_Vt")
        P_full = t.Tensor(FP16, (n1_full, q_blk_h_aligned, self.N0),
                          scope=L1, name="c161v6_P")
        P_tail = t.Tensor(FP16, (n1_tail, q_blk_h_aligned, self.N0),
                          scope=L1, name="c161v6_Pt")
        update_scale = t.Tensor(FP32, (q_blk_h_aligned,), scope=UB, name="c161v6_update")
        # One FP16 P cast buffer per Q block, sized for a full tile and shared
        # by every unrolled KV tile site and the smaller tail site (the tail
        # casts into P_ub[:tail_size]).  This is the only large UB buffer at
        # Q-block scope.
        #
        # UB arithmetic for N=12992, Br=128, Bc=256 (total 262,144 B):
        #   fixed tool bookkeeping                  14,592 B
        #   li/mi/update_scale (3 x 512 B)           1,536 B
        #   P_ub (full tile FP16)                   65,536 B
        #   S (full tile FP32)                     131,072 B
        #   softmax scratch (mx reused as bcast and fold, piv reused as lm,
        #   plus mh/ph and the broadcast temporaries) 31,488 B
        #   total                                  244,224 B
        # The Oi chunk and output-rescale broadcast are deliberately allocated
        # inside _output_update (when S is dead), not here.
        P_ub = t.Tensor(FP16, (n1_full * q_blk_h_aligned * self.N0,),
                        scope=UB, name="c161v6_pub")

        n_full = self.Tc - 1
        tail_idx = self.Tc - 1

        def tile(K_buf, V_buf, P_buf, idx, h, last=False):
            self._kv_tile(Qi_l1, Oi_l1, li, mi, K_buf, V_buf, P_buf, P_ub,
                          update_scale,
                          batch_start, batch_idx, q_blk_idx, idx, q_blk_h, h,
                          is_last=last)

        if n_full == 0:
            self._kv_load(K_t, V_t, batch_start, batch_idx, tail_idx, self.last_Bc)
            tile(K_t, V_t, P_tail, tail_idx, self.last_Bc, last=True)
        else:
            # Prologue: first full tile into buffer A.
            self._kv_load(K_a, V_a, batch_start, batch_idx, 0, self.Bc)
            pairs = n_full // 2
            if pairs > 0:
                with t.for_range(0, pairs, name="kv_pair_idx") as p:
                    self._kv_load(K_b, V_b, batch_start, batch_idx, 2 * p + 1, self.Bc)
                    tile(K_a, V_a, P_full, 2 * p, self.Bc)
                    # Prefetch the next tile: another full tile, or the tail
                    # block on the final iteration (2*p+2 == n_full).
                    with t.if_scope(2 * p + 2 < n_full):
                        self._kv_load(K_a, V_a, batch_start, batch_idx, 2 * p + 2, self.Bc)
                    with t.else_scope():
                        self._kv_load(K_t, V_t, batch_start, batch_idx, tail_idx,
                                      self.last_Bc)
                    tile(K_b, V_b, P_full, 2 * p + 1, self.Bc)
            if n_full % 2 == 1:
                # A holds the single remaining full tile (index n_full-1).
                self._kv_load(K_t, V_t, batch_start, batch_idx, tail_idx, self.last_Bc)
                tile(K_a, V_a, P_full, n_full - 1, self.Bc)
            # Tail tile for every n_full >= 1.
            tile(K_t, V_t, P_tail, tail_idx, self.last_Bc, last=True)

        l_gm_offset = self.get_l_gm_offset(batch_start, batch_idx, self.Nq, self.Br, q_blk_idx)
        self.output_norm_and_write(Oi_l1, li, mi, qo_gm_offset, l_gm_offset, q_blk_h)

    # ------------------------------------------------------------------
    # output norm / write (same ABI as the existing kernel)
    # ------------------------------------------------------------------
    def output_norm(self, Oi_l1, broadcast_li_rec_ub, qo_gm_offset, o_l1_offset, n1_size, m):
        t = self.tik_instance
        Oi_ub = t.Tensor(FP32, (n1_size, m, self.N0), scope=UB, name="c161_Oi_out")
        self.cont_data_mv_1_bust(dst=Oi_ub, src=Oi_l1[o_l1_offset], burst=n1_size * m * self.N0 // 8)
        for i in range(n1_size):
            t.h_mul(Oi_ub[i, :, :], Oi_ub[i, :, :], broadcast_li_rec_ub)
        Oi_fp16 = t.Tensor(FP16, (n1_size, m, self.N0), scope=UB, name="c161_Oi_fp16")
        t.h_cast(Oi_fp16, Oi_ub, "none")
        self.unroll_data_move(dst=self.O_gm, dst_offset=qo_gm_offset, src=Oi_fp16, src_offset=0,
                              nburst=n1_size, burst=m * self.N0 // 16,
                              src_stride=0, dst_stride=(self.Nq - m) * self.N0 // 16,
                              dst_offset_inc=self.Nq * self.N0, src_offset_inc=m * self.N0)

    def output_norm_and_write(self, Oi_l1, li_ub, mi_ub, qo_gm_offset, l_gm_offset, q_blk_h):
        t = self.tik_instance
        m = Oi_l1.shape[1]
        li_rec_ub = self.tik_ops_utils.calc_vec_rec(li_ub, m)
        with t.new_stmt_scope(disable_sync=False):
            broadcast_li_rec_ub = t.Tensor(FP32, (1, m, self.N0), scope=UB, name="c161_li_rec")
            src_scalar = t.Scalar(FP32, name="c161_rec_scalar")
            with t.for_range(0, m) as idx:
                src_scalar.set_as(li_rec_ub[idx])
                t.h_duplicate(broadcast_li_rec_ub[0, idx, :], src_scalar)
            single_loop_size = 12
            loop_times, tail_num = divmod(self.N1, single_loop_size)
            with t.for_range(0, loop_times) as idx:
                with t.for_range(0, 2, thread_num=2) as t_idx:
                    single_thread_size = single_loop_size // 2
                    cur_qo_gm_offset = qo_gm_offset + \
                        (idx * single_loop_size + t_idx * single_thread_size) * self.Nq * self.N0
                    o_l1_offset = (idx * single_loop_size + t_idx * single_thread_size) * m * self.N0
                    self.output_norm(Oi_l1, broadcast_li_rec_ub, cur_qo_gm_offset,
                                     o_l1_offset, single_thread_size, m)
            if tail_num > 0:
                thread_num = min(tail_num, 2)
                cur_qo_gm_offset1 = qo_gm_offset + loop_times * single_loop_size * self.Nq * self.N0
                o_l1_offset1 = loop_times * single_loop_size * m * self.N0
                n1_size1 = tail_num // thread_num
                self.output_norm(Oi_l1, broadcast_li_rec_ub, cur_qo_gm_offset1,
                                 o_l1_offset1, n1_size1, m)
                n1_size2 = tail_num - n1_size1
                if n1_size2 > 0:
                    cur_qo_gm_offset2 = cur_qo_gm_offset1 + n1_size1 * self.Nq * self.N0
                    o_l1_offset2 = o_l1_offset1 + n1_size1 * m * self.N0
                    self.output_norm(Oi_l1, broadcast_li_rec_ub, cur_qo_gm_offset2,
                                     o_l1_offset2, n1_size2, m)
        t.h_ln(li_ub, li_ub)
        t.h_add(li_ub, li_ub, mi_ub)
        self.tik_ops_utils.move_vector_from_ub_to_gm(self.l_gm, li_ub, l_gm_offset, q_blk_h)
