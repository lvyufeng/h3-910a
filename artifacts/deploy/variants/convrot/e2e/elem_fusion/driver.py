"""Drop-in candidate for ``long_block._once`` using :mod:`elem_fusion.ops`.

Import is side-effect free.  ``make_once(long_block)`` returns a callable with
the exact ``_once`` signature; ``install(long_block)`` patches it at runtime and
returns the previous function so a worker can restore it.

The function body is a verbatim adaptation of ``long_block._once``: same
projection call order, same AdaLN construction, same segment map, same gather
digests, same bank poison, same global attention call and the same return
value.  Only the elementwise helpers are replaced.
"""
from __future__ import annotations

import hashlib
import time

try:  # imported as a package (``from . import eps`` style) or flat on sys.path
    from . import ops as elem_ops
except ImportError:  # pragma: no cover - flat import used by the e2e workers
    import ops as elem_ops


def make_once(long_block, *, phase=None, bank_mode='cast_then_transpose',
              bf=None):
    """Build an ``_once`` replacement bound to *long_block*.

    phase: optional ``phase(name, seconds)`` callback.  When omitted, no timer
    is sampled and the function has no timing overhead.  The names match the
    C165 attribution keys: setup, qkv_elem, proj_qkv/out/fc1/fc2, attn,
    finish_elem.
    """
    lb = long_block
    bf_fn = bf or elem_ops.bf16_rne_expanded

    def once(torch, layer, x, co, si, tv, segments, live, global_attention,
             *, tile, collect, poison):
        now = time.perf_counter if phase is not None else None

        def mark(name, t0):
            if phase is not None:
                phase(name, time.perf_counter() - t0)

        t_all = now() if now is not None else None
        m = len(x)
        spans = lb.geometry(live, m, tile=tile)
        gathers = ({tag: hashlib.sha256() for tag in lb.c.PINS}
                   if collect else None)
        counts = dict.fromkeys(lb.OPS, 0)

        def aux(name):
            v = layer.aux(name)
            return (lb.c.c39.expanded(torch, v) if v.dtype == torch.int16
                    else v.float())

        def proj(key, u):
            if now is not None:
                t_proj = now()
            # A logically contiguous slice may carry a nonzero storage_offset.
            if u.storage_offset() != 0:
                u = u.clone(memory_format=torch.contiguous_format)
            w = layer.project(key, u.contiguous(), diagnostic=True)
            counts[key] += 1
            out = lb.c.c39.expanded(torch, w)
            if now is not None:
                mark('proj_' + key, t_proj)
            return out

        eps = lb.c.c39.EPS
        if now is not None:
            t_setup = now()
        aw = aux('adaln_proj.linear.weight')
        ab = aux('adaln_proj.linear.bias')
        mod = tv[:, 0:1] * aw[:, 0].contiguous()[None, :]
        for j in range(1, 8):
            mod.add_(tv[:, j:j + 1] * aw[:, j].contiguous()[None, :])
        mod = (mod + ab).view(len(tv), 3, 6, lb.H)
        lb.need(bool(mod.isfinite().all()), 'nonfinite AdaLN')
        # C166: 1.+mod is constant for the block; compute it once, not once per
        # segment of every tile.  Values are identical to the on-the-fly add.
        one_plus = elem_ops.make_one_plus(torch, mod)
        n1, n2, nq, nk = [aux(k) for k in ('norm1.weight', 'norm2.weight',
                                           'attn.q_norm.weight',
                                           'attn.k_norm.weight')]
        banks = [torch.empty((1, lb.HEADS, m, lb.D), device=x.device,
                             dtype=torch.float16) for _ in range(3)]
        if now is not None:
            mark('setup', t_setup)

        def shifted(v, w, ss, sc, seg):
            return elem_ops.shifted(torch, v, w, ss, sc, seg, mod, one_plus,
                                    eps, bf_fn)

        def gated(v, other, g, seg):
            return elem_ops.gated(torch, v, other, g, seg, mod, bf_fn)

        def rotate(v, w, bb, ee):
            return elem_ops.rotate(torch, v, w, bb, ee, co, si, eps, bf_fn)

        def add_qkv(b, e):
            n = e - b
            if now is not None:
                t_qkv = now()
            lb._update(gathers, 'input', x[b:e], b, live, torch)
            h = shifted(x[b:e], n1, 0, 1, lb.local_segments(segments, b, e))
            if now is not None:
                mark('qkv_elem', t_qkv)
            raw = proj('qkv', h).view(n, 3, lb.HEADS, lb.D)
            if now is not None:
                t_qkv = now()
            q = rotate(raw[:, 0], nq, b, e)
            k = rotate(raw[:, 1], nk, b, e)
            for i, v in enumerate((q, k, raw[:, 2])):
                elem_ops.bank_copy(torch, banks, i, b, e, v, mode=bank_mode)
            if now is not None:
                mark('qkv_elem', t_qkv)

        for b, e in spans:
            add_qkv(b, e)
        if poison and live < m:
            banks[1][:, :, live:, :].fill_(7.)
            banks[2][:, :, live:, :].fill_(-11.)
        # All q/k/v rows are available now.  CRITICAL: never move this call into
        # either tile loop; the denominator must cover all and only valid keys.
        if now is not None:
            t_attn = now()
        torch.npu.synchronize()
        attn = global_attention(*banks, n_pad=m - live)
        torch.npu.synchronize()
        banks.clear()
        if now is not None:
            mark('attn', t_attn)
        lb.need(attn.dtype == torch.float16
                and attn.shape == (1, lb.HEADS, m, lb.D)
                and attn.device == x.device, 'bad global attention')
        out = torch.empty_like(x)

        def finish(b, e):
            n = e - b
            seg = lb.local_segments(segments, b, e)
            if now is not None:
                t_fin = now()
            local = elem_ops.attention_local(torch, attn, b, e, n, lb.HEADS,
                                             lb.D, bf_fn)
            lb._update(gathers, 'attention', local, b, live, torch)
            if now is not None:
                mark('finish_elem', t_fin)
            mid = gated(x[b:e], proj('out', local), 2, seg)
            if now is not None:
                t_fin = now()
            lb._update(gathers, 'msa_residual', mid, b, live, torch)
            h = shifted(mid, n2, 3, 4, seg)
            if now is not None:
                mark('finish_elem', t_fin)
            gate, up = proj('fc1', h).split(lb.F, -1)
            if now is not None:
                t_fin = now()
            act = elem_ops.swiglu_act(torch, gate, up, bf_fn)
            lb._update(gathers, 'swiglu_to_fc2', act, b, live, torch)
            if now is not None:
                mark('finish_elem', t_fin)
            yy = gated(mid, proj('fc2', act), 5, seg)
            if now is not None:
                t_fin = now()
            lb._update(gathers, 'block_output', yy, b, live, torch)
            out[b:e].copy_(yy)
            if now is not None:
                mark('finish_elem', t_fin)

        for b, e in spans:
            finish(b, e)
        lb.need(counts == dict.fromkeys(lb.OPS, len(spans)),
                'missing projection tile')
        if now is not None:
            phase('once_s', time.perf_counter() - t_all)
        stations = ({tag: h.hexdigest() for tag, h in gathers.items()}
                    if gathers is not None else {})
        return out, stations, counts

    return once


def install(long_block, **kwargs):
    """Patch ``long_block._once`` with the candidate; return the old function."""
    previous = getattr(long_block, '_once', None)
    replacement = make_once(long_block, **kwargs)
    long_block._once = replacement
    return previous


def restore(long_block, previous):
    """Restore a previous ``_once`` returned by :func:`install`."""
    long_block._once = previous
