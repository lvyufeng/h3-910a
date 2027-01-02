"""C169 fifty-step lean + native AV decode with a media-tolerance measurement in place of the strict C140 media equality gate.

C169 is the C168 configuration unchanged (C118 process-private immutable bytes
cache, no per-transfer host copy, no per-block isfinite guard, float-status
register plus one host-side bit-pattern truth check per step, explicit numeric
tolerance comparisons, v3 fused activation/quantisation TIK kernel, `fa_next`
v6 attention kernel built in the run root).  The only change is the terminal
media gate: `c141_lean_runtime.need` is wrapped at runtime in this worker so
that the three bit-equality assertions (`C140 media mismatch`, `C140 clip
mismatch`, `incomplete decode evidence`) become a measurement of the produced
clip against the pinned C140 clip (video per-frame max-abs/PSNR, audio PCM
max-abs/relative RMS, container/codec metadata equality, both media digests).
Structural media failures still abort loudly; bit differences do not.  The
numeric tolerance `TOL` and every pinned/inherited file are unchanged.

Thresholds are a proposal for the user.  Until the user decides, the receipt
carries `verdict=Awaiting`, `disposition=AWAITING_USER_MEDIA_TOLERANCE_DECISION`
and `production_admitted=false`; C169 never reports Keep.
"""
from __future__ import annotations

import ctypes
import hashlib
from contextlib import contextmanager
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from . import c123_native_prefix as p, c169_cases as cases, c169_guard as guard, c169_media as media
    from . import c141_lean_runtime as runtime
    from . import c167_activation as act_tik
    c = p.c
else:
    import c123_native_prefix as p
    import c169_cases as cases
    import c169_guard as guard
    import c169_media as media
    import c141_lean_runtime as runtime
    import c167_activation as act_tik

c = p.c

NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'fa_next_kernel.py': '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c', 'fa_next_v6_kernel.py': '887e7fec0d1a0329f00c92b7bc9929cc9732ca26992998494eb499aedac87d0e', 'c167_activation.py': 'de1f8fde2fb4ae42de04f413156c13471219b30fbfd777c5b97fb24162600b2d', 'c169_media.py': '13c28b1ccbe063d57a3a629895ad85d62dda5bfa1afd7c6fd68b9c8a08e798b2', 'c169_guard.py': '200d57a99360e5e9adfa87f1a585d64936e30f400ad0865d0e66409f045eab69', 'c169_cases.py': '8e56fe20753953b8859f949617cb6f6d8c73bfd9d2c8e8f46a55a3c7b5843881', 'c169-admission.json': 'b65d04590a9381eb1a452ccbe7e72bfd3d297de8a101b12193eadecc2ed8bb49'}
ADMISSION_SHA = 'b65d04590a9381eb1a452ccbe7e72bfd3d297de8a101b12193eadecc2ed8bb49'
PLAN = json.loads('{"authorization":"user_requested_c169_media_tolerance_measurement_2027-01-02","c140_reference":{"clip_bytes":1123258,"clip_sha256":"bca2354b5c949f766807cc25b60013a9fde4c2a8f85494d18521f68faa1f7165","gate":"6754d35b7c5bc30aabd786a1511087e69f68c9c6b4a07fa74e0f044364923a6e","receipt":"d4a4c47ec90b8ab5b5c196da60894c4864321e00336f9dd5fa38b9227ffb58b6"},"cache":"c118_process_private_immutable_bytes_40_transient_blocks_without_per_transfer_copy","candidates":["c153_drop_redundant_scaled_q_finiteness_check","c154_no_per_transfer_host_copy_in_bytes_cache","c158_no_per_block_isfinite_plus_host_bit_truth_check","c161_c162_fa_next_attention_kernel","c167_fused_activation_tik_v3","c168_fa_next_v6_kv_prefetch","c169_media_tolerance_measurement_override"],"configuration":{"COMMENT":"8295947947","DISPOSITION":"AWAITING_USER_MEDIA_TOLERANCE_DECISION","DO_DECODE":true,"ENTRY":"c169_worker","KEY":"c169","LEASE_MINUTES":480,"MARGIN":14600,"PARENT":"e2e20261210c169","PHASE":"fifty_step_media_tolerance_measurement","RUN":"e2e20261210c169","SCOPE":"convrot_ts58_card0_c169","SECONDS":14400,"STATUS":"Awaiting","STEPS":50,"USE_CACHE":true},"decode":"decode_av_private_native_decode_v1_h264_aac; produced clip decoded and compared to the pinned C140 clip by measurement (C169), not by bit equality","equivalence":"C168 tolerance-based fifty-step numeric checks unchanged; terminal media quantified with a structural hard gate and a non-binding threshold proposal","fa_next_v6":{"block_dim":32,"key":"fa_next_v6_br128_bc256","metadata_sha256":"5f46a1deafd2d4ab56d91f15fdaf1aee18c1b208c72ff7dde2c9120eb4a3ca7f","object_sha256":"9e92a5cfb449a8e831e255db228c953c55e75700c58873672e47fb269ce38e42","probe_comment":"8217120931","probe_receipt_sha256":"668da25f8eb619a82d96f8313ac9fdea0d451adc741c57b2972bbe675870a1a6","route":"built_in_run_root","source":"fa_next_v6_kernel.py","source_sha256":"887e7fec0d1a0329f00c92b7bc9929cc9732ca26992998494eb499aedac87d0e","symbol":"fa_next_v6_br128_bc256__kernel0","v4_object_sha256":"89fe2b6bebfe3b25ab3f890d846da3748d2d4d7a5a2a14b9b1f3a0cdf501e8d7","v4_source_sha256":"9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c","variant":"v6_kv_prefetch"},"fallback":"host_side_bit_pattern_truth_check_once_per_step; sealed_C109_backend_switch_default_off","kernel_twin_delta":"disabled_for_clean_timing","media_tolerance":{"binding":false,"evidence":{"c146":{"note":"910A video VAE pure decode of the same synthetic latent twice: all frames differed, max abs 250, mean abs 4.284.","pure_decode_frames":107,"pure_decode_max_abs":250,"pure_decode_mean_abs":4.284173542153427,"source":"ts58_c146_20261210.json"},"c147":{"audio_max_abs":0.008973320946097374,"audio_mean_abs":8.045735739869997e-05,"note":"4090 reference path, same request twice: video bit-identical, audio PCM not bit-identical; a strict bitwise clip gate is not a property of the reference hardware.","source":"c147_4090_20261227/clip_compare.json","video_identical":true},"prior_receipts":{"c142":["bytes","bytes_sha256"],"c163":["bytes","bytes_sha256","rms_millidbfs_per_channel"],"c168":["bytes","bytes_sha256","rms_millidbfs_per_channel"],"note":"media container/codec metadata stayed equal to C140 in C142/C163/C168; only digests/sizes and (for C163/C168) audio RMS level differed."}},"measurements":["video per-frame max absolute RGB difference","video per-frame PSNR over 8-bit RGB (null when identical)","video differing-frame count, first differing frame, worst/mean PSNR","audio PCM max absolute difference and relative RMS (all channels and samples)","audio differing-sample count and per-channel statistics","container/codec/geometry metadata field equality","digests of both media objects (bytes, bytes_sha256, media dict, decoded arrays/PCM)"],"override":{"intercepted_messages":["C140 media mismatch","C140 clip mismatch","incomplete decode evidence"],"numeric_tolerance_changed":false,"pinned_file_modified":false,"target":"c141_lean_runtime.need"},"proposal_rule":{"audio_pcm_max_abs":"ceil(max(C147 reference repeat 8.973320946097374e-3, 1.25 * C169 measured max_abs), 1e-6)","audio_pcm_relative_rms":"ceil(1.25 * C169 measured relative_rms, 1e-6); no reference-hardware floor is available","note":"thresholds are a proposal for the user; C169 never evaluates them and never reports Keep; receipt carries binding=false and verdict=Awaiting","video_differing_frames":"recorded only; user decides","video_frame_max_abs":"recorded only (C146 observed 250)","video_frame_psnr_db":"floor(C169 worst-frame PSNR - 3.0 dB, 0.1) when any frame differs; no floor derived from C146 because identical-latent pure decodes differed on 107/107 frames"},"questions_for_user":["Audio PCM max_abs floor: accept C147 reference-path repeat 8.973e-3 as a lower bound, and what headroom over C169 measured?","Video PSNR threshold: what value, worst-frame or mean, and how many differing frames (C146 pure decode differed on 107/107, max 250)?","Audio relative RMS threshold: what value, and per-channel or overall?","Should thresholds be fixed against C140 or re-derived per run?","Accept C169 as measurement/proposal only (Awaiting, never Keep)?"],"schema":"h3.convrot.c169_media_tolerance/v1","status":"AWAITING_USER_DECISION","structural_hard_failures":["missing/unreadable clip or reference clip","file digest/size vs receipt or pinned C140","container/codec/geometry metadata inequality","wrong duration/frame count/sample rate","decode errors, corrupt frames, blank/static video","decoded frame/PCM shape inequality","non-finite decoded audio or unexpected decode exception"],"verdict":"Awaiting"},"method":"verbatim_copy_of_long_block._once_with_timers_only","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","numeric_tolerance":{"hash_equality_required":false,"kernel_delta":{"lse_relative_rms_max":1e-06,"note":"one fa_next block per step is also run on the sealed C109 twin; gate on the scale-free relative RMS and LSE relRMS (accepted issue-#30 baseline relRMS 1.6606e-4, max abs 0.015625); max abs is recorded, its magnitude depends on the sampled block","relative_rms_max":0.002},"model_numeric_relative_rms_max":0.05,"note":"explicit tolerance; model numeric fields are compared per step by the scale-free relative RMS sqrt(sum((got-want)^2)/sum(want^2)) over the matched scalars; hashes are recorded, not required to be equal; structure is required to be equal","structural_equality_required":true},"observation":"C168 numeric tolerance unchanged; media gate replaced at runtime by measurement of produced vs pinned C140 clips","phases":["setup","qkv_elem","proj_qkv","attn","finish_elem","proj_out","proj_fc1","proj_fc2"],"production_admitted":false,"question":"fifty_step_media_tolerance_measurement_against_C140","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c169-fifty-step-media-tolerance-measurement","status":"Awaiting","steps":50,"terminal_decode":"decode_av_private_native_decode_v1_h264_aac"}\n')
CONSTANTS_END = 'CONSTANTS_END'
MONITOR_FILE = 'monitor.json'
FA_NEXT_KEY = 'fa_next_v6_br128_bc256'
FA_NEXT_SYMBOL = 'fa_next_v6_br128_bc256__kernel0'
FA_NEXT_OBJECT_SHA256 = '9e92a5cfb449a8e831e255db228c953c55e75700c58873672e47fb269ce38e42'
FA_NEXT_METADATA_SHA256 = '5f46a1deafd2d4ab56d91f15fdaf1aee18c1b208c72ff7dde2c9120eb4a3ca7f'
FA_NEXT_SOURCE_SHA256 = '887e7fec0d1a0329f00c92b7bc9929cc9732ca26992998494eb499aedac87d0e'
FA_NEXT_BLOCK_DIM = 32
FA_NEXT_ROUTE = 'built_in_run_root'
FA_NEXT_V4_OBJECT_SHA256 = '89fe2b6bebfe3b25ab3f890d846da3748d2d4d7a5a2a14b9b1f3a0cdf501e8d7'
FA_NEXT_V4_SOURCE_SHA256 = '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c'
FA_NEXT_BUILD_TIMEOUT_S = 600


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _canon(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


class _StatusMonitor:
    """910A float-status register plus one host-side bit-pattern truth check per step (C158)."""

    def __init__(self):
        self.calls = 0
        self.entry_reads = 0
        self.entry_flagged_blocks = []
        self.clears = 0
        self.host_checks = 0
        self.host_nonfinite_words = 0
        self.host_check_s = 0.0
        self.status_s = 0.0
        self._fs = None

    def _tensor(self, t):
        if self._fs is None:
            self._fs = t.zeros(8, device=t.device('npu:0'))
        return self._fs

    def read_flagged(self, t):
        import torch_npu
        start = time.perf_counter()
        fs = self._tensor(t)
        values = [int(v) for v in torch_npu.npu_get_float_status(fs).cpu().tolist()]
        self.status_s += time.perf_counter() - start
        self.entry_reads += 1
        flagged = any(v != 0 for v in values)
        if flagged:
            self.entry_flagged_blocks.append(self.calls)
        return flagged

    def clear(self, t):
        import torch_npu
        start = time.perf_counter()
        torch_npu.npu_clear_float_status(self._tensor(t))
        self.status_s += time.perf_counter() - start
        self.clears += 1

    def host_truth(self, x):
        import torch
        start = time.perf_counter()
        host = x.view(torch.int16).cpu()
        positive = (host >= 0x7C00) & (host <= 0x7FFF)
        negative = (host <= -1) & (host >= -1024)
        nonfinite = int(positive.sum()) + int(negative.sum())
        self.host_check_s += time.perf_counter() - start
        self.host_checks += 1
        return nonfinite

    def summary(self):
        return dict(domain_calls=self.calls, status_entry_reads=self.entry_reads,
                    status_clears=self.clears,
                    status_flagged_blocks=self.entry_flagged_blocks[:64],
                    status_flagged_block_count=len(self.entry_flagged_blocks),
                    status_total_s=round(self.status_s, 6),
                    host_bit_checks=self.host_checks,
                    host_nonfinite_words=self.host_nonfinite_words,
                    host_check_total_s=round(self.host_check_s, 6),
                    blocks_per_step=BLOCKS_PER_STEP)


MON = _StatusMonitor()
BLOCKS_PER_STEP = 50
TWIN_ENABLED = False


class _Phases:
    """Per-layer phase attribution: fill / once / domain / kernel / release."""

    KEYS = ('fill_s', 'once_s', 'domain_s', 'kernel_s', 'release_s')

    def __init__(self):
        self.rows = []
        self.cur = None

    def begin(self, index):
        self.cur = dict(index=int(index), transient=int(index) >= 10,
                        fill_s=0.0, once_s=0.0, domain_s=0.0, kernel_s=0.0, release_s=0.0)
        self.rows.append(self.cur)
        return self.cur

    def add(self, key, dt):
        if self.cur is not None:
            self.cur[key] = self.cur.get(key, 0.0) + dt

    @staticmethod
    def _agg(rows):
        if not rows:
            return None
        out = {k: round(sum(r[k] for r in rows) / len(rows), 6) for k in _Phases.KEYS}
        out['blocks'] = len(rows)
        out['rest_s'] = round(sum(r['once_s'] - r['domain_s'] - r['kernel_s'] for r in rows)
                              / len(rows), 6)
        out['total_s'] = round(sum(r['fill_s'] + r['once_s'] + r['release_s'] for r in rows)
                               / len(rows), 6)
        return out

    def summary(self):
        rows = self.rows
        return dict(blocks=len(rows),
                    resident=self._agg([r for r in rows if not r['transient']]),
                    transient=self._agg([r for r in rows if r['transient']]),
                    all=self._agg(rows),
                    rows=rows[:400])


PHASES = _Phases()


ONCE_KEYS = ('setup', 'qkv_elem', 'proj_qkv', 'attn', 'finish_elem',
             'proj_out', 'proj_fc1', 'proj_fc2')


class _OncePhases:
    """Per-block breakdown inside the block driver (verbatim copy of long_block._once)."""

    def __init__(self):
        self.rows = []

    def begin(self):
        row = dict.fromkeys(ONCE_KEYS, 0.0)
        row['once_s'] = 0.0
        self.rows.append(row)
        return row

    @staticmethod
    def summary(rows):
        if not rows:
            return None
        out = {k: round(sum(r[k] for r in rows) / len(rows), 6) for k in ONCE_KEYS + ('once_s',)}
        out['blocks'] = len(rows)
        out['attn_share'] = round(out['attn'] / out['once_s'], 4) if out['once_s'] else None
        out['proj_total'] = round(out['proj_qkv'] + out['proj_out'] + out['proj_fc1']
                                  + out['proj_fc2'], 6)
        return out


ONCE = _OncePhases()


def _once_timed(torch, layer, x, co, si, tv, segments, live, global_attention, *, tile, collect,
                poison):
    """Verbatim copy of long_block._once with timers only; no arithmetic change."""
    import hashlib as _hashlib
    from long_block import (geometry, OPS, lane, c as _c, HEADS, D, F, H, local_segments,
                            _update, need)
    row = ONCE.begin()
    t_all = time.perf_counter()
    m = len(x); spans = geometry(live, m, tile=tile)
    gathers = {tag: _hashlib.sha256() for tag in _c.PINS} if collect else None
    counts = dict.fromkeys(OPS, 0)

    def bf(u):
        return lane._bf16_rne(torch, u.contiguous(), False)

    def aux(name):
        v = layer.aux(name)
        return _c.c39.expanded(torch, v) if v.dtype == torch.int16 else v.float()

    def proj(key, u):
        t = time.perf_counter()
        if u.storage_offset() != 0:
            u = u.clone(memory_format=torch.contiguous_format)
        w = layer.project(key, u.contiguous(), diagnostic=True)
        counts[key] += 1
        out = _c.c39.expanded(torch, w)
        row['proj_' + key] += time.perf_counter() - t
        return out

    def rms(u, w):
        return bf((u * torch.rsqrt(u.square().mean(-1, keepdim=True) + _c.c39.EPS)) * w)

    t0 = time.perf_counter()
    aw, ab = aux('adaln_proj.linear.weight'), aux('adaln_proj.linear.bias')
    mod = tv[:, 0:1] * aw[:, 0].contiguous()[None, :]
    for j in range(1, 8):
        mod.add_(tv[:, j:j + 1] * aw[:, j].contiguous()[None, :])
    mod = (mod + ab).view(len(tv), 3, 6, H)
    need(bool(mod.isfinite().all()), 'nonfinite AdaLN')
    n1, n2, nq, nk = [aux(k) for k in ('norm1.weight', 'norm2.weight', 'attn.q_norm.weight',
                                       'attn.k_norm.weight')]
    banks = [torch.empty((1, HEADS, m, D), device=x.device, dtype=torch.float16) for _ in range(3)]
    row['setup'] += time.perf_counter() - t0

    def shifted(v, w, ss, sc, seg):
        v = rms(v, w)
        return bf(torch.cat([v[a:z] * (1. + mod[t, k, sc]) + mod[t, k, ss] for a, z, t, k in seg]))

    def gated(v, other, g, seg):
        return bf(torch.cat([v[a:z] + mod[t, k, g] * other[a:z] for a, z, t, k in seg]))

    def rotate(v, w, bb, ee):
        v = rms(v, w)
        lo, hi = v[..., :48], v[..., 48:96]
        lhs, rhs = co[bb:ee], si[bb:ee]
        return torch.cat((bf(lo * lhs - hi * rhs), bf(hi * lhs + lo * rhs), v[..., 96:]), -1)

    def add_qkv(b, e):
        t = time.perf_counter()
        _update(gathers, 'input', x[b:e], b, live, torch)
        h = shifted(x[b:e], n1, 0, 1, local_segments(segments, b, e))
        row['qkv_elem'] += time.perf_counter() - t
        raw = proj('qkv', h).view(e - b, 3, HEADS, D)
        t = time.perf_counter()
        for i, v in enumerate((rotate(raw[:, 0], nq, b, e), rotate(raw[:, 1], nk, b, e), raw[:, 2])):
            banks[i][0, :, b:e, :].copy_(v.transpose(0, 1).to(torch.float16))
        row['qkv_elem'] += time.perf_counter() - t

    for b, e in spans:
        add_qkv(b, e)
    if poison and live < m:
        banks[1][:, :, live:, :].fill_(7.)
        banks[2][:, :, live:, :].fill_(-11.)
    t = time.perf_counter()
    torch.npu.synchronize()
    attn = global_attention(*banks, n_pad=m - live)
    torch.npu.synchronize()
    banks.clear()
    row['attn'] += time.perf_counter() - t
    need(attn.dtype == torch.float16 and attn.shape == (1, HEADS, m, D)
         and attn.device == x.device, 'bad global attention')
    out = torch.empty_like(x)

    def finish(b, e):
        t = time.perf_counter()
        n = e - b
        seg = local_segments(segments, b, e)
        local = bf(attn[0, :, b:e, :].transpose(0, 1).contiguous().reshape(n, HEADS * D).float())
        _update(gathers, 'attention', local, b, live, torch)
        row['finish_elem'] += time.perf_counter() - t
        mid = gated(x[b:e], proj('out', local), 2, seg)
        t = time.perf_counter()
        _update(gathers, 'msa_residual', mid, b, live, torch)
        h = shifted(mid, n2, 3, 4, seg)
        row['finish_elem'] += time.perf_counter() - t
        gate, up = proj('fc1', h).split(F, -1)
        t = time.perf_counter()
        act = bf(bf(gate / (1. + torch.exp(-gate))) * up)
        _update(gathers, 'swiglu_to_fc2', act, b, live, torch)
        row['finish_elem'] += time.perf_counter() - t
        yy = gated(mid, proj('fc2', act), 5, seg)
        t = time.perf_counter()
        _update(gathers, 'block_output', yy, b, live, torch)
        out[b:e].copy_(yy)
        row['finish_elem'] += time.perf_counter() - t

    for b, e in spans:
        finish(b, e)
    need(counts == dict.fromkeys(OPS, len(spans)), 'missing projection tile')
    row['once_s'] = time.perf_counter() - t_all
    return out, ({tag: h.hexdigest() for tag, h in gathers.items()} if gathers is not None else {}), counts


def _wrap_once():
    """Install the instrumented copy of the block driver."""
    p.core.lb._once = _once_timed


TOL = {
    'note': ('explicit tolerance; model numeric fields are compared per step by the scale-free '
             'relative RMS sqrt(sum((got-want)^2)/sum(want^2)) over the matched scalars; hashes '
             'are recorded, not required to be equal; structure is required to be equal'),
    'model_numeric_relative_rms_max': 5e-2,
    'kernel_delta': {
        'note': ('one fa_next block per step is also run on the sealed C109 twin; gate on the '
                 'scale-free relative RMS and LSE relRMS (accepted issue-#30 baseline relRMS '
                 '1.6606e-4, max abs 0.015625); max abs is recorded, its magnitude depends on '
                 'the sampled block'),
        'relative_rms_max': 2e-3,
        'lse_relative_rms_max': 1e-6,
    },
    'hash_equality_required': False,
    'structural_equality_required': True,
}


class _Tolerance:
    """Per-step tolerance report vs the pinned C140 reference numbers."""

    def __init__(self):
        self.steps = {}

    def step(self, i):
        return self.steps.setdefault(i, dict(
            numeric=dict(matched=0, relative_rms=0.0, max_abs=0.0, worst=[],
                         _diff_sq=0.0, _want_sq=0.0),
            hashes=dict(equal=0, different=0, different_names=[]),
            structural_ok=True, structural_errors=[]))

    def _numeric(self, i, name, got, want):
        rec = self.step(i)
        if got is None or want is None:
            return
        try:
            got = float(got)
            want = float(want)
        except (TypeError, ValueError):
            return
        diff = abs(got - want)
        denom = abs(want)
        rel = diff / denom if denom > 0 else (0.0 if diff == 0 else float('inf'))
        n = rec['numeric']
        n['matched'] += 1
        n['_diff_sq'] = n.get('_diff_sq', 0.0) + diff * diff
        n['_want_sq'] = n.get('_want_sq', 0.0) + want * want
        n['max_abs'] = max(n['max_abs'], diff)
        if rel > 1e-9:
            n['worst'].append(dict(name=name, got=got, want=want, abs=diff, rel=rel))
            n['worst'] = sorted(n['worst'], key=lambda z: -z['rel'])[:8]

    def _finish_step(self, i):
        rec = self.step(i)
        n = rec['numeric']
        out = {k: v for k, v in rec.items() if k != 'numeric'}
        num = {k: v for k, v in n.items() if k not in ('_diff_sq', '_want_sq')}
        # scale-free relative RMS over the matched scalar vector:
        # sqrt(sum((got-want)^2) / sum(want^2)).  A tiny-scale field (e.g. an
        # FP32 certificate max_abs of 2e-7) thus cannot dominate the number.
        want_sq = n.get('_want_sq', 0.0)
        num['relative_rms'] = ((n.get('_diff_sq', 0.0) / want_sq) ** 0.5
                               if want_sq > 0 else 0.0)
        out['numeric'] = num
        return out

    def _hash(self, i, name, got, want):
        rec = self.step(i)
        if got == want:
            rec['hashes']['equal'] += 1
        else:
            rec['hashes']['different'] += 1
            rec['hashes']['different_names'].append(name)

    def _structural(self, i, ok, why):
        rec = self.step(i)
        if not ok:
            rec['structural_ok'] = False
            rec['structural_errors'].append(why)

    def _terminal(self):
        return self.__dict__.setdefault('terminal', dict(
            structural_ok=True, structural_errors=[], hashes=dict(equal=0, different=0,
                                                                   different_names=[])))

    def _terminal_structural(self, ok, why):
        rec = self._terminal()
        if not ok:
            rec['structural_ok'] = False
            rec['structural_errors'].append(why)

    def _terminal_hash(self, name, got, want):
        rec = self._terminal()
        if got == want:
            rec['hashes']['equal'] += 1
        else:
            rec['hashes']['different'] += 1
            rec['hashes']['different_names'].append(name)

    def summary(self):
        out = {str(i): self._finish_step(i) for i in sorted(self.steps)}
        if hasattr(self, 'terminal'):
            out['terminal'] = self._terminal()
        return out


def _tol_walk(i, detail, ref_step, ref_walk):
    """Tolerance-based replacement for the bit-exact C140 walk comparison."""
    global TOLREPORT
    t = TOLREPORT
    refw = ref_step['walk']
    # structural: these must be exactly equal; only numeric values/sha are tolerated.
    for k in ('int8_launches', 'h2d_bytes'):
        t._structural(i, detail.get(k) == refw.get(k), 'walk %s step %d' % (k, i))
    t._structural(i, runtime._routes_of(detail) == refw.get('consumed_attention'),
                  'routing step %d' % i)
    t._structural(i, len(detail.get('layers', ())) == len(ref_walk.get('layers', ())) == 50,
                  'layer count step %d' % i)
    for k in ('first_input_live_sha256', 'video', 'audio', 'final_live_sha256'):
        if k in ('video', 'audio'):
            t._hash(i, 'walk.%s.sha256' % k, detail[k].get('sha256'), refw[k].get('sha256'))
            t._structural(i, detail[k].get('shape') == refw[k].get('shape')
                          and detail[k].get('dtype') == refw[k].get('dtype'),
                          'walk %s geometry step %d' % (k, i))
        else:
            t._hash(i, 'walk.%s' % k, detail[k], refw.get(k))
    t._hash(i, 'walk.final_all_rows_sha256', detail.get('final_all_rows_sha256'),
            ref_walk['layers'][-1].get('all_rows_sha256'))
    for j, (row, hist) in enumerate(zip(detail['layers'], ref_walk['layers'], strict=True)):
        t._structural(i, row['index'] == j and row['backend'] == hist['backend']
                      and row['domain'].get('certified') is True
                      and row['successful_int8_launches'] == hist['successful_int8_launches']
                      and row['tiles'] == hist['tiles'],
                      'layer %d/%d structure' % (i, j))
        t._numeric(i, 'layer%d.score_abs_bound' % j, row.get('score_abs_bound'),
                   hist.get('score_abs_bound'))
        for f in ('cube_upper', 'legacy_global', 'scaled_q_max', 'live_k_max'):
            t._numeric(i, 'layer%d.domain.%s' % (j, f),
                       row['domain'].get(f), hist['domain'].get(f))
        if 'dense' in hist:
            t._structural(i, row.get('dense') == hist['dense'], 'dense layer %d/%d' % (i, j))


def _tol_transition(i, row, ref_step):
    """Tolerance-based replacement for the bit-exact C140 transition comparison."""
    global TOLREPORT
    t = TOLREPORT
    for k in ('model_clocks_f32le', 'next_step_index'):
        t._structural(i, row.get(k) == ref_step.get(k), 'transition %s step %d' % (k, i))
    if 'next_native_clocks_f32le' in ref_step:
        t._structural(i, row.get('next_native_clocks_f32le')
                      == ref_step['next_native_clocks_f32le'],
                      'next clocks step %d' % i)
    t._structural(i, row.get('terminal_rows') is True if ref_step.get('terminal_rows') is True
                  else 'terminal_rows' not in row, 'terminal-row marker step %d' % i)
    for role in ('video', 'audio'):
        got = row.get('native_update', {}).get(role, {})
        want = ref_step.get('native_update', {}).get(role, {})
        for f in ('max_abs', 'max_normalized', 'delta'):
            t._numeric(i, 'native_update.%s.%s' % (role, f), got.get(f), want.get(f))
        t._structural(i, got.get('words') == want.get('words'),
                      'native_update.%s.words step %d' % (role, i))
        t._numeric(i, 'native_update.%s.changed' % role, got.get('changed'), want.get('changed'))
    for k, (got, want) in enumerate(zip(row.get('next_targets', ()),
                                        ref_step.get('next_targets', ()))):
        t._hash(i, 'next_targets[%d].sha256' % k, got.get('sha256'), want.get('sha256'))
        t._structural(i, got.get('shape') == want.get('shape')
                      and got.get('dtype') == want.get('dtype'),
                      'next_targets[%d] geometry step %d' % (k, i))
    _tol_check(i)


def _tol_check(i):
    """Enforce the explicit tolerance at the end of step i (structure + numeric + kernel)."""
    t = TOLREPORT
    rec = t.step(i)
    num = t._finish_step(i)['numeric']
    p.need(rec['structural_ok'], 'tolerance structural failure step %d: %s'
           % (i, '; '.join(rec['structural_errors'][:4])))
    p.need(num['relative_rms'] <= TOL['model_numeric_relative_rms_max'],
           'model numeric relative RMS %.4g over tolerance at step %d'
           % (num['relative_rms'], i))
    twin = _FA_STATE.get('twin', {}).get('per_step', {}).get(i)
    if twin is not None:
        kt = TOL['kernel_delta']
        p.need(twin['finite'] is True, 'fa_next twin non-finite at step %d' % i)
        p.need(twin['relative_rms'] is not None and twin['relative_rms'] <= kt['relative_rms_max'],
               'fa_next kernel relative RMS %.4g over tolerance at step %d'
               % (twin['relative_rms'], i))
        p.need(twin['lse_relative_rms'] <= kt['lse_relative_rms_max'],
               'fa_next kernel LSE relative RMS %.4g over tolerance at step %d'
               % (twin['lse_relative_rms'], i))


def _tol_refined_sites(saved, steps):
    """Tolerance-based refined-site comparison: same sites, numeric bounds within tolerance.

    The pinned lean runtime compares ``mine == want`` positionally against the
    C140 refined list.  We keep the exact site list (step, layer, method) and
    compare ``cube_upper`` numerically with the shared tolerance; ``worst_head``
    and ``unresolved`` stay structural.  A subclass of list gives the tolerance
    equality so ``r['refined_sites']`` still carries our measured numbers.
    """
    t = TOLREPORT
    mine = []
    for i in range(steps):
        for j, row in enumerate(saved[f'walk-{i}']['layers']):
            d = row['domain']
            if d.get('method') == 'refined_partition':
                runtime.refined.verify_report(d)
                mine.append(dict(step=i, layer=j, method=d['method'],
                                 worst_head=d['worst_head'], cube_upper=d['cube_upper'],
                                 unresolved=d['unresolved']))
    return _ToleranceSites(mine)


class _ToleranceSites(list):
    """A list of refined sites whose equality against the C140 list is tolerance-based."""

    def __eq__(self, other):
        t = TOLREPORT
        if not isinstance(other, list):
            return False
        if len(other) != len(self):
            t._structural(0, False, 'refined site count %d != %d' % (len(self), len(other)))
            return False
        ok = True
        for a, b in zip(self, other):
            if a.get('step') != b.get('step') or a.get('layer') != b.get('layer') \
                    or a.get('method') != b.get('method'):
                t._structural(a.get('step', 0), False,
                              'refined site identity %r != %r' % (a, b))
                ok = False
                continue
            t._structural(a['step'], a.get('unresolved') == b.get('unresolved')
                          and a.get('unresolved') == [],
                          'refined site step %d unresolved' % a['step'])
            a['worst_head_equal'] = a.get('worst_head') == b.get('worst_head')
            t._numeric(a['step'], 'refined.layer%d.cube_upper' % a['layer'],
                       a.get('cube_upper'), b.get('cube_upper'))
            rec = t.step(a['step'])
            num = t._finish_step(a['step'])['numeric']
            if num['relative_rms'] > TOL['model_numeric_relative_rms_max'] \
                    or not rec['structural_ok']:
                ok = False
        return ok

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = None


class _ToleranceTerminal(dict):
    """C140 terminal dict whose equality against this run's terminal is tolerance-based.

    Structure must match: same sampler-ledger keys, same request/phase/mode, same
    step count, same per-step block_calls/fa_calls, and the same schedule tables
    hash (tables depend only on the request).  The terminal row hashes
    (video_rows_sha256 / audio_rows_sha256) and the per-step target hashes are
    recorded as different, not required to be equal; the 50-step walk and
    transition comparisons already record their numeric deltas per step.
    """

    def __eq__(self, other):
        t = TOLREPORT
        if not isinstance(other, dict):
            return False
        same = True
        for k in ('tables_sha256',):
            if self.get(k) != other.get(k):
                TOLREPORT._terminal_structural(False, 'terminal ' + k + ' differs')
                same = False
        TOLREPORT._terminal_hash('video_rows_sha256',
                                 other.get('video_rows_sha256'), self.get('video_rows_sha256'))
        TOLREPORT._terminal_hash('audio_rows_sha256',
                                 other.get('audio_rows_sha256'), self.get('audio_rows_sha256'))
        a, b = self.get('sampler_ledger', {}), other.get('sampler_ledger', {})
        for k in ('request_sha256', 'phase', 'mode', 'terminal_denoise', 'completed',
                  'nfe', 'updates', 'attempted_steps', 'schedule_intervals',
                  'planned_evaluations', 'requested_steps', 'next_sigma_video',
                  'next_sigma_audio', 'tables_sha256'):
            if a.get(k) != b.get(k):
                TOLREPORT._terminal_structural(False, 'sampler_ledger ' + k + ' differs')
                same = False
        sa, sb = a.get('steps', ()), b.get('steps', ())
        if len(sa) != len(sb):
            TOLREPORT._terminal_structural(False, 'sampler_ledger step count differs')
            same = False
        for x, y in zip(sa, sb):
            if (x.get('index'), x.get('block_calls'), x.get('fa_calls')) != \
                    (y.get('index'), y.get('block_calls'), y.get('fa_calls')):
                TOLREPORT._terminal_structural(False, 'sampler_ledger step %r differs' % x.get('index'))
                same = False
                break
            TOLREPORT._terminal_hash('sampler_ledger.step[%s].video' % x.get('index'),
                                     x.get('video_target_sha256'), y.get('video_target_sha256'))
            TOLREPORT._terminal_hash('sampler_ledger.step[%s].audio' % x.get('index'),
                                     x.get('audio_target_sha256'), y.get('audio_target_sha256'))
        return same

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = None


class _TolerantRef(dict):
    """C140 reference receipt view with the terminal dict wrapped for tolerance comparison."""

    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        if key == 'terminal' and isinstance(value, dict) and not isinstance(value, _ToleranceTerminal):
            value = _ToleranceTerminal(value)
            dict.__setitem__(self, key, value)
        return value


_ORIGINAL_WALK = runtime._compare_walk
_ORIGINAL_TRANSITION = runtime._compare_transition
_ORIGINAL_REFINED = runtime._refined_sites
TOLREPORT = _Tolerance()


_FA_STATE = dict(handle=None, symbol=FA_NEXT_SYMBOL, enabled=False,
                 calls=0, c109_calls=0, built=None, route=FA_NEXT_ROUTE,
                 registered_symbol=None)


def _fallback_requested():
    return os.environ.get('FA_NEXT_FALLBACK', '0') == '1'


ACT_TIK_FALLBACK_ENV = 'ACT_TIK_FALLBACK'
_ACT_STATE = dict(installed=False, kernels={}, handles={}, calls=0,
                  calls_by_shape={}, activation_s=0.0, build_s=0.0)
_ACT_ORIGINAL_CALL = None


def _act_fallback_requested():
    return os.environ.get(ACT_TIK_FALLBACK_ENV, '0') == '1'


def _fused_activation_call(self, t, block, k):
    """One v3 fused activation/quantisation kernel launch for a [M, k] tile.

    Mirrors the probe's ``candidate_call``: allocate the packed [K/32, M, 32]
    int8 and [M] fp32 scale outputs, fence predecessor torch work, launch the
    raw kernel on the current stream, then synchronise.  ``self.aux`` holds the
    same 32-byte 17/-19 constants the projection GEMM already uses.
    """
    m = block.shape[0]
    key = (m, k)
    ent = _ACT_STATE['handles'].get(key)
    if ent is None:
        raise RuntimeError('no fused activation kernel for %dx%d' % (m, k))
    handle, symbol, blocks = ent
    t0 = time.perf_counter()
    a = t.empty((k // 32, m, 32), dtype=t.int8, device=block.device)
    scale = t.empty((m,), dtype=t.float32, device=block.device)
    stream = ctypes.c_void_p(t.npu.current_stream().npu_stream)
    # self.lib is _FencedBridge(torch, _INT8Dispatch(raw_lib)) in the resident
    # store; _INT8Dispatch only admits the sealed INT8 GEMM symbols, so unwrap
    # to the raw bridge for the activation kernel (its launches are counted in
    # _ACT_STATE, not in the INT8 GEMM dispatch table).
    raw_lib = self.lib
    for _ in range(3):
        nxt = getattr(raw_lib, 'lib', None)
        if nxt is None or nxt is raw_lib:
            break
        raw_lib = nxt
    t.npu.synchronize()
    ptrs = [z.data_ptr() for z in (block, self.aux[0], self.aux[1], a, scale)]
    rc = raw_lib.fa910a_launch(handle, symbol, blocks, *ptrs, stream)
    if rc != 0:
        raise RuntimeError('fused activation launch rc=%d' % rc)
    if raw_lib.fa910a_sync(stream) != 0:
        raise RuntimeError('fused activation stream sync failed')
    dt = time.perf_counter() - t0
    _ACT_STATE['activation_s'] += dt
    _ACT_STATE['calls'] += 1
    label = '%dx%d' % (m, k)
    _ACT_STATE['calls_by_shape'][label] = _ACT_STATE['calls_by_shape'].get(label, 0) + 1
    return a, scale


def _patched_resident_projection_call(self, x, *, diagnostic=False, stations=False):
    """Verbatim copy of block_projections.ResidentProjection.__call__.

    Only the activation line and the pack line are replaced by one
    ``_fused_activation_call``; every other line (input guards, GEMM launch,
    dequantisation, word store, station return, output concat) is unchanged.
    """
    bp = p.ls.bp
    bp._diagnostic_only(diagnostic); bp._runtime_guard(self.torch)
    t, npu, s = self.torch, self.npu, self.s
    M = bp.M
    bp.need(self.handle and x.device == t.device('npu:0') and x.dtype == t.float32 and x.is_contiguous()
            and x.ndim == 2 and 0 < x.shape[0] and x.shape[1] == s.k and x.storage_offset() == 0
            and not x.requires_grad and npu.get_npu_format(x) in (0, 2),
            'expected dense FP32 positive M and matching K on physical 0')
    bp.need(not stations or x.shape[0] == M, 'full station output restricted to one complete tile')
    with t.inference_mode():
        outputs = []
        for start in range(0, x.shape[0], M):
            block = x[start:start + M]; live = len(block)
            if live != M:
                block = t.nn.functional.pad(block, (0, 0, 0, M - live))
            a, scale = _fused_activation_call(self, t, block, s.k)
            if stations:
                q = a.transpose(1, 0, 2).contiguous().reshape(M, s.k)
            y = t.empty((s.n // 16, M, 16), device=x.device, dtype=t.int32)
            args = (a, self.w, *self.aux, y)
            bp.common.exact_gm_operands(t, npu, args,
                                        ((s.k // 32, M, 32), (s.n // 64, s.k // 32, 64, 32),
                                         (32,), (32,), (s.n // 16, M, 16)))
            stream = ctypes.c_void_p(t.npu.current_stream().npu_stream)
            bp.need(self.lib.fa910a_launch(self.handle, self.symbol, s.blocks,
                                           *(z.data_ptr() for z in args), stream) == 0, 'i8 launch')
            bp.need(self.lib.fa910a_sync(stream) == 0, 'i8 stream sync')
            acc = y.transpose(0, 1).contiguous().view(M, s.n)
            f = acc.float().mul_(scale.view(M, 1)).mul_(self.ws.view(1, s.n)).add_(0.0)
            out = bp.lane.word_store(t, f)
            if stations:
                return out, acc, q, scale
            outputs.append(out[:live])
        return outputs[0] if len(outputs) == 1 else t.cat(outputs)


def install_activation_tik(root, lib):
    """Build, digest-verify, seal and register the v3 kernels; patch the projection path."""
    global _ACT_ORIGINAL_CALL
    t0 = time.monotonic()
    records = act_tik.build_kernels(root)
    handles = act_tik.register_kernels(records, root, lib, c.read_generated,
                                       c.sealed_kernel_object)
    by_shape = {}
    for (m, k), handle in handles.items():
        rec = records[act_tik.C167_EXPECTED[(m, k)]['name']]
        by_shape[(m, k)] = (handle, rec['symbol'].encode('ascii'), rec['block_dim'])
    bp = p.ls.bp
    if _ACT_ORIGINAL_CALL is None:
        _ACT_ORIGINAL_CALL = bp.ResidentProjection.__call__
    bp.ResidentProjection.__call__ = _patched_resident_projection_call
    _ACT_STATE.update(installed=True, kernels=records, handles=by_shape,
                      build_s=round(time.monotonic() - t0, 3))
    return _ACT_STATE


def _activation_summary():
    records = _ACT_STATE.get('kernels') or {}
    kernels = []
    for name in sorted(records):
        r = records[name]
        kernels.append({k: r.get(k) for k in (
            'm', 'k', 'name', 'symbol', 'block_dim', 'pack_mode', 'preferred_pack_mode',
            'object', 'object_sha256', 'metadata', 'metadata_sha256', 'build_s',
            'source', 'variant')})
    calls = _ACT_STATE['calls']
    return dict(
        installed=_ACT_STATE['installed'],
        fallback_requested=_act_fallback_requested(),
        calls=calls,
        calls_by_shape=dict(sorted(_ACT_STATE['calls_by_shape'].items())),
        activation_total_s=round(_ACT_STATE['activation_s'], 6),
        activation_avg_ms=(round(_ACT_STATE['activation_s'] / calls * 1000.0, 4)
                           if calls else None),
        build_total_s=_ACT_STATE.get('build_s'),
        kernels=kernels,
        substitution=('block_projections.ResidentProjection.__call__: '
                      'activation_lane._activation_math + '
                      'q.view(M,K//32,32).transpose(0,1).contiguous() -> one v3 fused '
                      'activation/quantisation TIK call'),
        note=('all projection tiles are M=1024 (the last 704-row tile is zero-padded to 1024 '
              'exactly like the baseline); every call uses the same pinned v3 kernel'),
    )


def build_fa_next(root):
    """Build the fa_next v6 TIK object inside the private run root from the pinned source.

    Same recipe as fa_next/build_fa_next_v6.py: import the pinned
    fa_next_v6_kernel module from the private root, set the 910A compile
    platform, construct FlashAttentionFwd with the exact NZ descriptor and
    TilingStrategy('sparse'), compute_process(), then copy the emitted
    kernel_meta .o/.json into <root>/fa_cache/<key>/.  The hardcoded c161 root
    used by the standalone builder is never read: the route is
    ``built_in_run_root`` and the object/metadata sha256 values and exported
    symbol are verified against the measured v6 pins before registration.
    """
    key = FA_NEXT_KEY
    root = Path(root).resolve()
    work = root / ('build_' + key)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(mode=0o700)
    dest = root / 'fa_cache' / key
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(mode=0o700, parents=True)
    source = root / 'fa_next_v6_kernel.py'
    p.need(source.is_file() and _file_sha(source) == FA_NEXT_SOURCE_SHA256,
           'fa_next v6 pinned source missing or changed')
    import tbe.common.platform as plat
    plat.set_current_compile_soc_info('Ascend910A')
    os.environ['FA_BR'] = '128'
    os.environ['FA_BC'] = '256'
    os.environ.setdefault('FA_NEXT_VARIANT', 'v4')  # ignored by v6; matches the standalone builder env
    import fa_next_v6_kernel
    p.need(Path(fa_next_v6_kernel.__file__).resolve() == source.resolve(),
           'fa_next v6 module is not the pinned private-root source')
    from flash_attention.ops.flash_attention.tiling_strategy.strategy import TilingStrategy
    b, h, n, d = 1, 56, 12992, 128
    nz = [b, h, d // 16, n // 16, 16, 16]

    def desc(ori):
        return {'shape': list(nz), 'ori_shape': list(ori), 'dtype': 'float16', 'format': 'NZ'}

    prev = os.getcwd()
    os.chdir(work)
    start = time.monotonic()
    try:
        instance = fa_next_v6_kernel.FlashAttentionFwd(
            q=desc([b, h, n, d]), k=desc([b, h, n, d]), v=desc([b, h, n, d]),
            attn_mask=None, dropout_mask=None, alibi_mask=None,
            tiling_stgy=TilingStrategy.from_strategy_name('sparse'),
            kernel_name=key, disable_debug=True)
        instance.core_num = min(instance.core_num, 32)
        instance.compute_process()
        src_o = work / 'kernel_meta' / (key + '.o')
        src_j = work / 'kernel_meta' / (key + '.json')
        p.need(src_o.is_file() and src_j.is_file(),
               'fa_next v6 build produced no object/metadata')
        shutil.copy2(src_j, dest / (key + '.json'))
        shutil.copy2(src_o, dest / (key + '.o'))
    finally:
        os.chdir(prev)
    obj = dest / (key + '.o')
    meta_path = dest / (key + '.json')
    meta = json.loads(meta_path.read_text())
    sha = _file_sha(obj)
    meta_sha = _file_sha(meta_path)
    p.need(sha == FA_NEXT_OBJECT_SHA256,
           'fa_next v6 object digest differs from the measured probe object: ' + sha)
    p.need(meta_sha == FA_NEXT_METADATA_SHA256,
           'fa_next v6 metadata digest differs from the measured probe metadata: ' + meta_sha)
    symbol = meta.get('kernelName')
    p.need(isinstance(symbol, str) and symbol == FA_NEXT_SYMBOL,
           'fa_next v6 metadata exported symbol differs: %r' % (symbol,))
    p.need(meta.get('blockDim') == FA_NEXT_BLOCK_DIM,
           'fa_next v6 metadata blockDim differs: %r' % (meta.get('blockDim'),))
    p.need(meta.get('binFileName') == key and meta.get('binFileSuffix') == '.o',
           'fa_next v6 metadata file identity differs')
    p.need(meta.get('sha256') == FA_NEXT_OBJECT_SHA256,
           'fa_next v6 metadata object sha differs')
    p.need(meta.get('coreType') == 'AiCore'
           and meta.get('magic') == 'RT_DEV_BINARY_MAGIC_ELF',
           'fa_next v6 metadata ABI differs')
    return dict(key=key, object=str(obj), object_sha256=sha,
                metadata=str(meta_path), metadata_sha256=meta_sha,
                block_dim=meta.get('blockDim'), kernel_name=symbol,
                exported_symbol=symbol,
                build_s=round(time.monotonic() - start, 3),
                source='fa_next_v6_kernel.py', source_sha256=FA_NEXT_SOURCE_SHA256,
                variant='v6_kv_prefetch', route=FA_NEXT_ROUTE,
                built_in_root=str(root),
                v4_object_sha256=FA_NEXT_V4_OBJECT_SHA256)


def install_fa_next(root, lib):
    """Build, verify, seal and register the fa_next v6 object; wrap raw_call dispatch."""
    info = build_fa_next(root)
    _FA_STATE['built'] = info
    obj = Path(info['object'])
    raw = c.read_generated(obj, 8 << 20, root=root)
    p.need(_sha(raw) == FA_NEXT_OBJECT_SHA256, 'fa_next v6 object bytes changed')
    symbol = info['exported_symbol']
    p.need(isinstance(symbol, str) and symbol == FA_NEXT_SYMBOL,
           'fa_next v6 exported symbol differs before registration')
    with c.sealed_kernel_object(raw) as (fd, path):
        handle = lib.fa910a_register(os.fsencode(path), symbol.encode('ascii'))
    p.need(handle, 'fa_next v6 registration failed')
    _FA_STATE.update(handle=handle, symbol=symbol, enabled=True,
                     route=info['route'], registered_symbol=symbol)
    return handle


def _kernel_delta(t, y_fa, l_fa, y_109, l_109):
    """Numeric delta of one fa_next v6 block against the sealed C109 twin on the same operands.

    Returns relative RMS ``sqrt(sum((fa-109)^2)/sum(109^2))`` and max abs over
    the whole FP16 output tensor (all heads and rows, as the issue-#30 probe
    did), plus the FP32 LSE relative RMS, word-difference fraction and
    finiteness.  This is a sampled per-step kernel delta (one block per step),
    not a re-run of the probe.
    """
    import numpy as np
    a = y_fa.detach().cpu().numpy().astype(np.float32).reshape(-1)
    b = y_109.detach().cpu().numpy().astype(np.float32).reshape(-1)
    diff = a - b
    sdiff = float(np.dot(diff, diff))
    sbase = float(np.dot(b, b))
    max_abs = float(np.abs(diff).max())
    wa = y_fa.detach().cpu().numpy().view(np.uint16).reshape(-1)
    wb = y_109.detach().cpu().numpy().view(np.uint16).reshape(-1)
    word_diff = int(np.count_nonzero(wa != wb))
    la = l_fa.detach().cpu().numpy().astype(np.float32).reshape(-1)
    lb = l_109.detach().cpu().numpy().astype(np.float32).reshape(-1)
    ldiff = la - lb
    lrms = float(np.sqrt(float(np.dot(ldiff, ldiff)) / max(float(np.dot(lb, lb)), 1e-30)))
    return dict(words=int(a.size), relative_rms=float(np.sqrt(sdiff / sbase)) if sbase else None,
                max_abs=max_abs, word_differences=word_diff,
                word_difference_fraction=word_diff / a.size,
                lse_relative_rms=lrms, lse_max_abs=float(np.abs(ldiff).max()),
                finite=bool(np.isfinite(a).all() and np.isfinite(b).all()
                            and np.isfinite(la).all() and np.isfinite(lb).all()))


def wrap_raw_call():
    """Dispatch the sealed-C109 attention call to the fa_next v6 object instead.

    The lean runtime calls ``p.fused.raw_call(op, handle, sym, s, k, v)``; for a
    sealed-C109 backend it passes ``op.fused`` and ``p.fused.site.SYM``.  We
    intercept exactly that pair and send the same scaled-Q/K/V operands through
    the fa_next v6 handle and symbol (the exported v6 metadata symbol).  Everything else (C79 at layers < 45 /
    step 1 < 37) passes through unchanged.  With FA_NEXT_FALLBACK=1 the
    original call is used.

    On the first fa_next block of each step (one block per step), a twin sealed
    C109 launch is run on the same operands and the output delta recorded:
    the accepted fa_next numeric baseline is re-measured in the real e2e path
    (the I/O operands are identical to C109's; only the kernel differs).  The
    fa_next launch is re-run afterwards so the model consumes the fa_next
    output, exactly as in the non-twin blocks.
    """
    original = p.fused.raw_call
    site_sym = p.fused.site.SYM
    twin = _FA_STATE.setdefault('twin', dict(per_step={}, done=set()))

    def dispatch(op, handle, sym, s, k, v):
        if (_FA_STATE['enabled'] and not _fallback_requested()
                and handle == op.fused and sym == site_sym):
            p.need(isinstance(_FA_STATE['symbol'], str), 'fa_next symbol must be str')
            idx = _FA_STATE['calls']
            _FA_STATE['calls'] += 1
            t0 = time.perf_counter()
            y_fa = original(op, _FA_STATE['handle'], _FA_STATE['symbol'], s, k, v)
            PHASES.add('kernel_s', time.perf_counter() - t0)
            # MON.calls counts domain() entries across all backends (50 per step);
            # the domain call for this block has already happened.  Use it, not
            # the fa_next-only counter, because step 0 has no C109/fa_next call.
            step = (MON.calls - 1) // BLOCKS_PER_STEP
            block = (MON.calls - 1) % BLOCKS_PER_STEP
            if TWIN_ENABLED and step not in twin['done']:
                twin['done'].add(step)
                l_fa = op.buf['l'].detach().clone()
                y_109 = original(op, op.fused, site_sym, s, k, v)
                l_109 = op.buf['l'].detach().clone()
                delta = _kernel_delta(op.t, y_fa, l_fa, y_109, l_109)
                delta.update(step=step, block=block)
                twin['per_step'][step] = delta
                # restore the fa_next result into the shared scratch buffers
                original(op, _FA_STATE['handle'], _FA_STATE['symbol'], s, k, v)
            return y_fa
        if handle == op.fused:
            _FA_STATE['c109_calls'] += 1
        return original(op, handle, sym, s, k, v)

    p.fused.raw_call = dispatch
    return original


class _CandidateProxy(runtime.w135._FusedProxy):
    """C135 domain guard with the float-status monitor instead of the tensor finiteness checks."""

    def domain(self, op, q, k, v, n_pad, row):
        t0 = time.perf_counter()
        try:
            return self._domain(op, q, k, v, n_pad, row)
        finally:
            PHASES.add('domain_s', time.perf_counter() - t0)

    def _domain(self, op, q, k, v, n_pad, row):
        t = op.t
        p.need(n_pad == 2 and op.guard() and all(
            x.shape == p.core.raw.G.shape and x.device == t.device('npu:0')
            and x.dtype == t.float16 and x.is_contiguous() for x in (q, k, v)), 'wrong QKV')
        MON.calls += 1
        if (MON.calls - 1) % BLOCKS_PER_STEP == 0:
            words = MON.host_truth(q)
            MON.host_nonfinite_words += words
            p.need(words == 0, 'host bit-pattern truth check found non-finite words')
        MON.read_flagged(t)
        MON.clear(t)
        s = (q * p.core.raw.q65.SCALE).contiguous()
        report = row['domain'] = {}

        def check():
            p.need(op.guard() is True and time.monotonic() < self.deadline - 15
                   and t.npu.current_device() == 0
                   and int(t.npu.current_stream().npu_stream) == op.stream,
                   'expired or changed stream')

        def prepare():
            p.ls._memory(t, runtime.w135.CERT_RESERVE_BYTES, p.ref.RESERVE, p.ref.LIMIT)

        runtime.refined.certify(t, s, k, op.guard, report, live=p.core.L,
                                wide=p.fused.q100.wide, check=check, prepare=prepare)
        p.need(report.get('certified') is True, 'refined domain did not certify')
        row['score_abs_bound'] = report['cube_upper']
        return s


class _NoCopyCache(runtime.cache._BytesCache):
    """C118 bytes cache whose payload is a buffer built once and never copied per transfer."""

    def _build(self, shape, reader):
        base = runtime.cache.base
        n, k = shape
        size = n * k
        base._need(type(n) is int and type(k) is int and 0 < size <= self.budget - self.bytes,
                   'cache hard cap')
        raw = reader()
        base._need(len(raw) == size, 'source span size')
        hs = hashlib.sha256(raw).hexdigest()
        packed = runtime.cache.ls.bp.pack_static_weight(raw, n, k)
        del raw
        base._need(len(packed) == size, 'packed extent')
        hp = hashlib.sha256(packed).hexdigest()
        buffer = bytearray(packed)
        del packed
        base._need(type(buffer) is bytearray
                   and hashlib.sha256(buffer).hexdigest() == hp,
                   'buffered publication digest')
        self.identity()
        return runtime.cache._Entry(size, hs, hp, buffer)

    def transfer(self, key, shape, reader, put):
        base = runtime.cache.base
        base._need(not self.closed, 'closed host cache')
        fresh = key not in self.entries
        try:
            self.identity()
            if fresh:
                start = time.perf_counter()
                ent = self._build(shape, reader)
                self.build_s += time.perf_counter() - start
            else:
                ent = self.entries[key]
                base._need(type(ent.payload) is bytearray
                           and ent.size == len(ent.payload) == shape[0] * shape[1],
                           'cache geometry')
            self.identity()
            start = time.perf_counter()
            put(ent.payload)
            self.slot_copy_s += time.perf_counter() - start
            self.temporary_copy_bytes += ent.size
            self.identity()
            if fresh:
                self.entries[key] = ent
                self.bytes += ent.size
                self.misses += 1
            else:
                self.hits += 1
                self.hit_bytes += ent.size
        except BaseException:
            self.close()
            raise


class _NoCopyCandidate(runtime.cache._Candidate):
    """C118 candidate whose cache hands `_put` the payload without a per-transfer copy."""
    @contextmanager
    def layer(self, index):
        """Time the store take/transfer separately from the block compute and the release."""
        PHASES.begin(index)
        inner = super().layer(index)
        t0 = time.perf_counter()
        borrow = inner.__enter__()
        PHASES.add('fill_s', time.perf_counter() - t0)
        try:
            yield borrow
        except BaseException as exc:
            t1 = time.perf_counter()
            inner.__exit__(type(exc), exc, exc.__traceback__)
            PHASES.add('release_s', time.perf_counter() - t1)
            raise
        else:
            t1 = time.perf_counter()
            inner.__exit__(None, None, None)
            PHASES.add('release_s', time.perf_counter() - t1)


    def __init__(self, st, plan, authorize):
        super().__init__(st, plan, authorize)
        self.cache.close()
        self.cache = _NoCopyCache(plan['worker_payload_cap'], self._source_identity)

    def receipt(self):
        r = super().receipt()
        r['backend'] = ('private Python bytearray built once; payload handed to _put '
                        'without a per-transfer host copy')
        return r


def _dump_report():
    """Write the tolerance report and monitor summary next to the private receipt."""
    try:
        root = p.core.folder(cases.KEY)
        raw = _canon(dict(
            once=ONCE.summary(ONCE.rows),
            once_by_step=[ONCE.summary(ONCE.rows[i * BLOCKS_PER_STEP:(i + 1) * BLOCKS_PER_STEP])
                          for i in range(cases.STEPS)],
            once_rows=ONCE.rows[:400],
            phases=PHASES.summary(),
            activation_tik=_activation_summary(),
            tolerance=TOLREPORT.summary(),
            tolerance_policy=TOL,
            fa_next=dict(handle_present=_FA_STATE['handle'] is not None,
                         integrated=_FA_STATE['enabled'],
                         fallback_requested=_fallback_requested(),
                         route=_FA_STATE.get('route'),
                         registered_symbol=_FA_STATE.get('registered_symbol'),
                         v4_object_pin=FA_NEXT_V4_OBJECT_SHA256,
                         v6_object_pin=FA_NEXT_OBJECT_SHA256,
                         v6_metadata_pin=FA_NEXT_METADATA_SHA256,
                         attention_calls=_FA_STATE['calls'],
                         c109_fallback_calls=_FA_STATE['c109_calls'],
                         built=_FA_STATE['built'],
                         twin_per_step={str(k): v for k, v in
                                        sorted(_FA_STATE.get('twin', {}).get('per_step', {}).items())}),
            monitor=MON.summary()))
        p.c.write_new(root / 'tolerance-report.json', raw)
        if MEDIA_STATE.get('result') is not None:
            p.c.write_new(root / 'media-tolerance.json',
                          _canon(MEDIA_STATE['result']))
    except Exception:
        pass


_MEDIA_ORIGINAL_NEED = runtime.need
MEDIA_STATE = dict(ctx=None, result=None)


def _record_media_result(r, result):
    MEDIA_STATE['result'] = result
    r['status'] = cases.STATUS
    r['verdict'] = cases.STATUS
    r['keep'] = False
    r['production_admitted'] = False
    r['media_tolerance'] = result
    r['media_tolerance_verdict'] = result.get('verdict')
    r['media_tolerance_status'] = result.get('status')
    r['media_tolerance_binding'] = False
    r['media_tolerance_disposition'] = cases.DISPOSITION
    return result


def _run_media_measurement():
    """Measure produced vs pinned C140 media exactly once and cache the report."""
    if MEDIA_STATE['result'] is not None:
        return MEDIA_STATE['result']
    ctx = MEDIA_STATE['ctx']
    original = _MEDIA_ORIGINAL_NEED
    original(ctx is not None, 'C169 media measurement has no context')
    r, auth = ctx['r'], ctx['auth']
    original(auth() is True, 'expired before media measurement')
    original(runtime.C140_CLIP == cases.C140_REFERENCE['clip_sha256']
             and runtime.C140_CLIP_BYTES == cases.C140_REFERENCE['clip_bytes'],
             'pinned C140 media reference constants changed')
    try:
        produced_raw = c.read_generated(ctx['root'] / 'clip.mp4', 16 << 20,
                                        root=ctx['root'])
        reference_raw = c.read_generated(ctx['root140'] / 'clip.mp4', 16 << 20,
                                         root=ctx['root140'])
    except Exception as exc:
        result = media.failure_result(
            f'cannot read clip media: {type(exc).__name__}: {exc}')
        return _record_media_result(r, result)
    original(auth() is True, 'expired after reading media')
    produced_media = r.get('media')
    reference_media = ctx['ref'].get('media') if isinstance(ctx['ref'], dict) else None
    try:
        result = media.compare_media_bytes(
            produced_raw, reference_raw, produced_media, reference_media,
            expected_produced_sha256=(produced_media or {}).get('bytes_sha256'),
            expected_reference_sha256=runtime.C140_CLIP,
            expected_reference_bytes=runtime.C140_CLIP_BYTES)
    except Exception as exc:
        result = media.failure_result(
            f'media measurement failed: {type(exc).__name__}: {exc}')
    _record_media_result(r, result)
    original(auth() is True, 'expired after media measurement')
    return result


def _media_need(cond, code=None, *args, **kwargs):
    """Narrow runtime substitution for the three pinned C140 media bit-gates.

    Only the exact three gate messages are handled; every other ``need`` call
    is delegated to the pinned implementation unchanged.  Structural media
    failures still raise through the original ``need``.
    """
    if code not in ('C140 media mismatch', 'C140 clip mismatch',
                    'incomplete decode evidence'):
        return _MEDIA_ORIGINAL_NEED(cond, code, *args, **kwargs)
    result = _run_media_measurement()
    ok = result.get('structural', {}).get('ok') is True
    ctx = MEDIA_STATE['ctx']
    r = ctx['r']
    if code == 'C140 media mismatch':
        if ok:
            return None
        errors = result.get('structural', {}).get('errors') or ['media measurement failed']
        _MEDIA_ORIGINAL_NEED(False, 'C169 media structural failure: '
                             + '; '.join(str(e) for e in errors[:4]))
    if code == 'C140 clip mismatch':
        produced = result.get('digests', {}).get('produced', {})
        clip = r.get('clip')
        if (ok and isinstance(clip, dict) and clip.get('path') == 'clip.mp4'
                and clip.get('bytes') == produced.get('bytes')
                and clip.get('sha256') == produced.get('bytes_sha256')):
            return None
        _MEDIA_ORIGINAL_NEED(False,
                             'C169 media structural failure: produced clip receipt mismatch')
    if code == 'incomplete decode evidence':
        produced = result.get('digests', {}).get('produced', {})
        clip = r.get('clip')
        decode = r.get('decode')
        if (ok and r.get('full_clip') is True and r.get('completed_clips') == 1
                and r.get('generation_nfe') == cases.STEPS
                and isinstance(r.get('media'), dict)
                and r['media'].get('model_media_verified') is True
                and r.get('decode_cann_pin_correction', {}).get('restored') is True
                and isinstance(decode, dict) and decode.get('cann_env_sha256') == guard.CANN
                and isinstance(clip, dict)
                and clip.get('sha256') == produced.get('bytes_sha256')):
            return None
        _MEDIA_ORIGINAL_NEED(False,
                             'C169 media structural failure: incomplete decode evidence')
    return _MEDIA_ORIGINAL_NEED(cond, code, *args, **kwargs)


def main():
    runtime.w135._FusedProxy = _CandidateProxy
    runtime.cache._Candidate = _NoCopyCandidate
    original_measure = runtime._measure

    def measure(cfg, t, npu, lib, auth, ctrl, parent, r, save, deadline, begin):
        root = cfg['root']
        r['fa_next'] = dict(integrated=False, fallback_requested=_fallback_requested(),
                            route=FA_NEXT_ROUTE, v4_object_pin=FA_NEXT_V4_OBJECT_SHA256,
                            v6_object_pin=FA_NEXT_OBJECT_SHA256,
                            v6_metadata_pin=FA_NEXT_METADATA_SHA256)
        try:
            install_fa_next(root, lib)
            wrap_raw_call()
            _wrap_once()
            r['fa_next'].update(
                integrated=_FA_STATE['enabled'],
                built=_FA_STATE['built'],
                handle_present=_FA_STATE['handle'] is not None,
                fallback_requested=_fallback_requested(),
                route=_FA_STATE.get('route'),
                registered_symbol=_FA_STATE.get('registered_symbol'),
                tolerance_policy=TOL)
        except Exception as exc:
            r['fa_next'].update(integrated=False, install_error=str(exc)[:400])
            if not _fallback_requested():
                raise
        r['activation_tik'] = dict(installed=False,
                                   fallback_requested=_act_fallback_requested())
        try:
            install_activation_tik(root, lib)
            r['activation_tik'].update(_activation_summary())
        except BaseException as exc:
            r['activation_tik'].update(installed=False, install_error=str(exc)[:400])
            if not _act_fallback_requested():
                raise
            r['activation_tik']['fallback_requested'] = True
        if _fallback_requested():
            runtime._compare_walk = _ORIGINAL_WALK
            runtime._compare_transition = _ORIGINAL_TRANSITION
            runtime._refined_sites = _ORIGINAL_REFINED
        else:
            runtime._compare_walk = _tol_walk
            runtime._compare_transition = _tol_transition
            runtime._refined_sites = _tol_refined_sites
            cfg['ref'] = _TolerantRef(cfg['ref'])
        MEDIA_STATE['ctx'] = dict(r=r, root=root, root140=cfg['root140'],
                                  ref=cfg['ref'], auth=auth)
        runtime.need = _media_need
        try:
            return original_measure(cfg, t, npu, lib, auth, ctrl, parent, r, save,
                                    deadline, begin)
        finally:
            r['tolerance'] = TOLREPORT.summary()
            r['tolerance_policy'] = TOL
            r['fa_next_calls'] = dict(attention=_FA_STATE['calls'],
                                      c109_fallback=_FA_STATE['c109_calls'])
            r['fa_next_kernel_delta'] = {str(k): v for k, v in
                                         sorted(_FA_STATE.get('twin', {}).get('per_step', {}).items())}
            r.setdefault('activation_tik', {}).update(_activation_summary())
            rows = ONCE.rows
            r['once'] = ONCE.summary(rows)
            r['once_by_step'] = [ONCE.summary(
                rows[i * BLOCKS_PER_STEP:(i + 1) * BLOCKS_PER_STEP])
                for i in range(cases.STEPS)]

    runtime._measure = measure
    try:
        return runtime.worker_main(cases, guard, __file__, new_pins=NEW_PINS, plan=PLAN,
                                   admission_sha=ADMISSION_SHA)
    finally:
        _dump_report()


if __name__ == '__main__':
    raise SystemExit(main())
