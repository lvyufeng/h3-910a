"""C70: replay the C64 fenced D64 recipe, then audit real first VAE Q/K/V.

One new private, preregistered worker, two scratch allocations in that worker.
C64 showed no physical layout mismatch and did not isolate the ordering fault.
Use initialized ND backing as explicit preparation, not a claimed layout fix.
No sampler, audio, finished video, new object, or decoder-enrollment receipt.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import signal
import time
import traceback
import warnings
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import c58_decode_fa as c58, c64_fenced_decode_fa as c64, decode_av as d, fa_plain_scratch as plain
else:
    import c58_decode_fa as c58
    import c64_fenced_decode_fa as c64
    import decode_av as d
    import fa_plain_scratch as plain

RUN = 'e2e20261210c70'
PARENT = 'e2e20261210c63'
COMMENT = '7581257942'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
BUDGET, MARGIN = 420, 550
PRIOR_SHA = '6d2163a7aca354c61e1abc12c3c4f694ffa0b92900bc8ac9416485bea0fc1368'
C64_SOURCE = 'f69574299b24642d69f7867f55278cb0d48e9580eddcec15d09d9ee1a55f3d20'
DECODE_SOURCE = '347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053'
GOMP_SHA = '611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43'
G = c58.NATIVE
SCALE = .125
TILE = (1, 24, 7, 16, 16)
SEED = 701241
LATENT_SHA = 'cd15e5815067cdab329f0b23a3257feac396faaea8c76e60715d99117a1b9406'
ANCHORS = ((0, 0), (1, 15), (3, 16), (5, 127), (7, 128), (10, 255),
           (13, 256), (17, 511), (19, 1024), (23, 1791), (29, 1792), (31, 1796))
MAX_ABS = c58.ABS_ORACLE_LIMIT
MAX_RRMSE = .02
MIN_REFERENCE_RMS = .01
MAX_HBM = 12 << 30
need = c64.need


def prior_control(raw):
    need(c64._sha(raw) == PRIOR_SHA, 'missing exact registered C64 receipt')
    r = d._json(raw)
    a = r['replay_artifact']
    q = r['comparison']
    rows = r['legs']['raw_both']
    need((r['run_id'], r['parent'], r['schema'], r['phase']) ==
         (c64.RUN, PARENT, 'h3.convrot.c64_fenced_decoder_fa/v1', 'synthetic_comparison_complete')
         and r['completed'] is True and r['fa_kernel_pins'] is None and r['decoder_checked'] is False
         and r['driver_sha256'] == c58.DRIVER_SHA and r['c58_fixture_sha256'] == c64.C58_SOURCE
         and r['rejected_c58_receipt_sha256'] == c64.C58_RECEIPT and r['runtime']['device_scope'] == 'Ascend910A/physical0'
         and r['runtime']['process_math_modes_restored'] is True and r['process_local_fa_bindings_restored'] is True
         and (a['object_sha256'], a['metadata_sha256'], a['cache_key'], a['key_seq_limit'], a['symbol'], a['block_dim']) ==
         (c64.OBJ_SHA, c64.META_SHA, c64.STEM, G.live, c64.SYMBOL, c64.CORES), 'wrong C64 native object or scope')
    need(q['classification'] == 'unresolved_baseline_restoration_drift' and q['exact_baseline_restoration'] is False
         and r['cold_stock_uniform']['matches_c58_all_zero'] is True
         and all(q[k] is True for k in ('physical_prelaunch_audit_complete', 'fully_fenced_raw_nz_gate',
                                        'fully_fenced_raw_o_and_l_written', 'fully_fenced_wrapper_vs_raw_exact'))
         and all(q['six_fixture_gate'][k] is True for k in ('both_fences', 'raw_both'))
         and c64._leg_pass(rows) and c64._raw_gate(rows), 'C64 did not justify a fenced repeat')
    for row in rows.values():
        need(c64._prelaunch_valid(row['raw_prelaunch']) and c64._output_written(row)
             and row['raw_to_reported_word_differences'] == 0 and row['tolerance_abs'] == MAX_ABS,
             'incomplete C64 physical/numeric proof')
    return a, rows


class FencedD64:
    """Same pinned mask/object; private scratch, explicit pre- and post-fences."""
    def __init__(self, t, npu, lib, handle, authorize, *, initial_qkv, label):
        self.t, self.npu, self.lib, self.handle, self.auth = t, npu, lib, handle, authorize
        need(handle and authorize() is True, 'invalid raw handle or lease')
        self.dev = t.device('npu:0')
        self.stream = int(t.npu.current_stream().npu_stream)
        need(self.stream > 0, 'no current native stream')
        self.scratch = plain.PlainScratch.allocate(t, npu, G)
        self.scale = t.empty((math.prod(G.shape),), dtype=t.float16, device=self.dev).view(G.shape)
        self.proof = self.scratch.prove(t, npu)
        self.initial_qkv = initial_qkv
        self.label = label

    def check(self):
        need(self.auth() is True and self.t.npu.current_device() == 0
             and int(self.t.npu.current_stream().npu_stream) == self.stream
             and not self.t.is_autocast_enabled('npu'), 'C70 lease/stream or math scope changed')

    def run(self, qkv, row, *, before_raw=None):
        t, dev, lib, s, stream = self.t, self.dev, self.lib, self.scratch, self.stream
        self.check()
        need(len(qkv) == 3 and all(x.device == dev and x.dtype == t.float16 and tuple(x.shape) == G.shape
                                   and x.is_contiguous() and not x.requires_grad for x in qkv), 'wrong original D64 FP16 operands')
        need(s.prove(t, self.npu) == self.proof, 'GM proof drift')
        for name, x in s.bases.items():
            x.fill_((c64.SENTINELS[name] if self.initial_qkv else 0.) if name in ('q', 'k', 'v') else c64.SENTINELS[name])
        start = time.monotonic_ns()
        t.mul(qkv[0], SCALE, out=self.scale)
        for name, x in zip(('q', 'k', 'v'), (self.scale, qkv[1], qkv[2]), strict=True):
            c64.copy_to_nz(x, s.views[name])
        if before_raw is not None:
            row['pre_audit_stream_sync_rc'] = c64._drain_torch_and_raw(t, lib, stream)
            before_raw(s.views, self.proof)
        self.check()
        expected = (self.handle, c64.SYMBOL.encode('ascii'), c64.CORES, *(s.bases[k].data_ptr() for k in plain.NAMES))
        trace = row['fence_trace'] = {}
        proxy = c64.FenceBridge(lib, t.npu.synchronize, expected, stream, before=True, after=True, trace=trace)
        proxy.fa910a_launch(*expected, ctypes.c_void_p(stream))
        out = c64.torch_unpack(s.views['o'])  # ACL sync happened before reshape
        t.npu.synchronize()
        c64._extent_check(t, out, dev)
        row['pack_launch_unpack_sync_wall_s'] = (time.monotonic_ns() - start) / 1e9
        need(out.data_ptr() != s.bases['o'].data_ptr() and s.prove(t, self.npu) == self.proof,
             'unpacked O aliases launch scratch or its descriptor drifted')
        self.check()
        return out


def replay(t, np, runner, prior, result):
    result.update(label=runner.label, gm=runner.proof, cases={})
    cases = result['cases']
    read = c64.PhysicalRead(np, runner.lib)
    ref = raw_ref = None
    for name in c58.CASES:
        host = c58.fixture(np, name)
        qkv = tuple(t.from_numpy(x).to(runner.dev) for x in host)
        row = cases[name] = dict(operand_sha256=c64._fixture_sha(host), raw_prelaunch={}, raw_output_gates={})
        need(row['operand_sha256'] == prior[name]['operand_sha256'], 'C58 fixture bytes changed: ' + name)
        def audit(scratch, desc):
            c64.audit_before_raw(np, host, scratch, desc, read, proof=row['raw_prelaunch'])
        o = runner.run(qkv, row, before_raw=audit)
        nd, raw_nd, packet = c64._read_outputs(np, t, runner.lib, runner.stream, runner.scratch.views, runner.proof, read, o)
        row.update(packet, result_sha256=c64._sha(nd))
        ref = c64._gate_case_set(np, cases, ref, name, nd, row)
        raw_ref = c64._gate_case_set(np, {}, raw_ref, name, raw_nd, row['raw_output_gates'])
        row['exact_vs_c64_fenced'] = all(row[k]['sha256'] == prior[name][k]['sha256'] for k in ('raw_o', 'raw_l'))
        need(c64._prelaunch_valid(row['raw_prelaunch']) and c64._output_written(row) and row['oracle_passed'] is True
             and row['raw_output_gates']['oracle_passed'] is True and row['raw_to_reported_word_differences'] == 0
             and row['exact_vs_c64_fenced'], 'same-object C58 synthetic gate failed: ' + name)
        del qkv, host, o, nd, raw_nd
    need(c64._leg_pass(cases) and c64._raw_gate(cases), 'C58 boundary, mask or repeat did not pass')
    result['passed'] = True


def repeat_exact(first, second):
    return all(first['cases'][name]['result_sha256'] == second['cases'][name]['result_sha256']
               and first['cases'][name]['raw_l']['sha256'] == second['cases'][name]['raw_l']['sha256'] for name in c58.CASES)


def vector_reference(t, q, k, v, *, anchors=ANCHORS, true_keys=G.live, scale=SCALE):
    """Independent on-device FP32 softmax/PV rows, no matmul, SDPA, or TBE.

    Compare the original exact Half operands; replicate the pinned driver's
    Half scale, then compute the oracle entirely in FP32 vector operations.
    At most one head's K/V is widened at a time. CPU tests use small tensors.
    """
    need(q.dtype == k.dtype == v.dtype == t.float16 and q.device == k.device == v.device
         and q.shape == k.shape == v.shape and q.ndim == 4 and q.shape[0] == 1 and 0 < true_keys <= q.shape[2],
         'invalid independent oracle operands')
    need(not t.is_autocast_enabled(q.device.type) and 0 < len(anchors) <= 32
         and all(0 <= h < q.shape[1] and 0 <= i < true_keys for h, i in anchors), 'wrong oracle anchors or math mode')
    out = []
    for h, i in anchors:
        qs = (q[0, h, i] * scale).float()
        kk, vv = k[0, h, :true_keys].float(), v[0, h, :true_keys].float()
        scores = (kk * qs[None]).sum(dim=1, dtype=t.float32)
        p = (scores - scores.max()).exp()
        normalizer = p.sum(dtype=t.float32)
        need(scores.dtype == p.dtype == vv.dtype == t.float32 and bool(t.isfinite(scores).all())
             and bool(t.isfinite(normalizer)) and float(normalizer) >= 1., 'invalid native FP32 score/exp/reduce')
        out.append((vv * (p / normalizer)[:, None]).sum(dim=0, dtype=t.float32))
    rows = t.stack(out)
    need(rows.dtype == t.float32 and rows.device == q.device and bool(t.isfinite(rows).all()), 'bad native FP32 reference output')
    return rows


def row_metrics(t, actual, expected):
    need(actual.device == expected.device and actual.shape == expected.shape and actual.ndim == 2
         and actual.dtype == t.float16 and expected.dtype == t.float32, 'wrong sampled station dtype or shape')
    a = actual.float()
    delta = a - expected
    err2 = (delta * delta).mean(dim=1)
    rms = (expected * expected).mean(dim=1).sqrt()
    nz = rms >= MIN_REFERENCE_RMS
    relative = err2.sqrt() / rms.clamp_min(MIN_REFERENCE_RMS)
    summary = dict(max_abs=float(delta.abs().max()), mean_squared_error=float(err2.mean()),
                   max_row_rmse=float(err2.max().sqrt()), reference_rms=float((expected * expected).mean().sqrt()),
                   max_row_relative_rmse=float(t.where(nz, relative, t.zeros_like(relative)).max()),
                   nontrivial_rows=int(nz.sum()), absolute_limit=MAX_ABS, relative_rmse_limit=MAX_RRMSE,
                   sampled_components=actual.numel())
    need(all(math.isfinite(x) for x in summary.values()), 'nonfinite native score error')
    summary['passed'] = (summary['nontrivial_rows'] > 0 and summary['max_abs'] <= MAX_ABS
                         and summary['max_row_relative_rmse'] <= MAX_RRMSE)
    return summary


def _padded(t, q, k, v, dev):
    shape = (1, G.live, G.heads, G.dim)
    need(all(x.device == dev and x.dtype == t.float16 and tuple(x.shape) == shape
             and bool(t.isfinite(x).all()) for x in (q, k, v)), 'original post-RoPE decoder Q/K/V ABI or finiteness')
    padded = tuple(t.zeros(G.shape, dtype=t.float16, device=dev) for _ in range(3))
    for dst, x in zip(padded, (q, k, v), strict=True):
        dst[:, :, :G.live].copy_(x.transpose(1, 2))
    return padded


def _actual_attention(t, runner, q, k, v, report):
    dev = runner.dev
    pq, pk, pv = _padded(t, q, k, v, dev)
    report.update(source_qkv_shape=list(q.shape), source_qkv_dtype=str(q.dtype), anchors=ANCHORS,
                  valid_keys=G.live, raw_calls={}, oracle='on-NPU FP32 multiply/exp/reduction over every real key')
    begin = time.monotonic_ns()
    expected = vector_reference(t, pq, pk, pv)
    t.npu.synchronize()
    report['reference_wall_s'] = (time.monotonic_ns() - begin) / 1e9
    reference_words = None
    for mode in ('clean', 'poison_tail', 'restored'):
        if mode == 'poison_tail':
            pk[:, :, G.live:].fill_(32.)
            pk[:, :, G.live+1::2].fill_(-32.)
            pk[:, :, G.live, 0].fill_(48.)
            pv[:, :, G.live:].fill_(-3.)
            pv[:, :, G.live+1::2].fill_(3.)
        elif mode == 'restored':
            pk[:, :, G.live:].zero_()
            pv[:, :, G.live:].zero_()
        row = report['raw_calls'][mode] = {}
        out = runner.run((pq, pk, pv), row)
        live = out[:, :, :G.live]
        ell = runner.scratch.views['l']
        row.update(finite=bool(t.isfinite(out).all()) and bool(t.isfinite(ell).all()),
                   nonzero_live=bool((live != 0).any()), output_sentinel_gone=not bool((out == c64.SENTINELS['o']).any()),
                   logsum_sentinel_gone=not bool((ell == c64.SENTINELS['l']).any()))
        need(all(row[z] is True for z in ('finite', 'nonzero_live', 'output_sentinel_gone', 'logsum_sentinel_gone')),
             'invalid actual decoder FA O/L content: ' + mode)
        row['oracle_error'] = row_metrics(t, t.stack([out[0,h,i] for h,i in ANCHORS]), expected)
        need(row['oracle_error']['passed'], 'actual decoder sampled FP32 oracle rejected: ' + mode)
        words = live.contiguous().view(t.int16)
        if reference_words is None:
            reference_words = words
        row['all_live_half_words_exact_vs_clean'] = bool(t.equal(words, reference_words))
        need(row['all_live_half_words_exact_vs_clean'], 'actual decoder tail mask/repeat changed live words')
        del out, live, words
    report['sampled_attention_passed'] = True


def frozen_latent(np):
    """Fixed seed, exact binary fractions, not sampler output or a user input."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    return rng.integers(-384, 385, size=TILE, dtype=np.int16).astype('<f4') * np.float32(1/256)


@contextmanager
def _prefix_on_device(t, model, first, dev, report):
    inner, dec = model.model, model.model.decoder
    # Execute original packed projection, rotary and normalization; only move
    # modules actually touched before the first attention. No weight casting.
    items = (inner.post_quant_conv, dec.x_embedder, dec.pos_embed, first.norm1,
             first.attn.to_qkv, first.attn.norm_q, first.attn.norm_k)
    need(all(isinstance(m, t.nn.Module) for m in items) and len({id(m) for m in items}) == len(items),
         'unexpected VAE prefix module layout')
    register = dec.register_tokens
    need(isinstance(register, t.nn.Parameter) and register.device.type == 'cpu' and register.dtype == t.float32
         and tuple(register.shape) == (1, 4, G.heads * G.dim), 'unexpected original register tokens')
    moved = []
    try:
        for m in items:
            moved.append(m)
            m.to(device=dev)
        dec.register_tokens = t.nn.Parameter(register.detach().to(dev), requires_grad=register.requires_grad)
        t.npu.synchronize()
        params = tuple(p for m in items for p in m.parameters()) + (dec.register_tokens,)
        need(all(p.device == dev and p.dtype == t.float32 for p in params)
             and all(b.device == dev and (not b.is_floating_point() or b.dtype == t.float32) for m in items for b in m.buffers()),
             'decoder prefix left original FP32 storage contract')
        need(all(p.device.type == 'cpu' and p.dtype == t.float32 for b in dec.transformer_blocks[1:] for p in b.parameters()),
             'non-prefix block materialized')
        report['prefix_device_parameter_bytes'] = sum(p.nbytes for p in params)
        yield
        need(all(p.device == dev and p.dtype == t.float32 for p in params), 'prefix parameter drift')
    finally:
        dec.register_tokens = register
        for m in reversed(moved):
            m.to(device='cpu')
        t.npu.synchronize()
        report['prefix_restored_to_cpu'] = True


def _video_identities(auth):
    all_roles = d._role_objects(ROOT / 'component-identities-323.json')
    roles = {k: v for k, v in all_roles.items() if k.startswith('video_vae/')}
    d._check_role_names(d.MODEL, roles)
    stamps = {}
    for name, row in sorted(roles.items()):
        d._permit(auth)
        p, n, algo = d.MODEL / name, row['bytes'], row['algorithm']
        need(algo in ('git_blob_sha1', 'sha256') and (name in d.WEIGHTS or n <= 1 << 20), 'video identity size or algorithm')
        sha, stamp, _ = d._digest_file(p, maximum=n, exact=n, git_blob=algo == 'git_blob_sha1', authorize=auth)
        need(sha == row['digest'], 'original video bytes changed: ' + name)
        stamps[p] = stamp
    need(len(stamps) == 18, 'video release object census changed')
    d._verify_stamps(stamps)
    return roles, stamps


def original_prefix(t, npu, np, auth, runner, report):
    d._target(ROOT, auth)
    report['acl_precision_mode_observed'] = d._runtime(t, npu)
    report['phase'] = 'verify_original_video_payload'
    start = time.monotonic_ns()
    roles, stamps = _video_identities(auth)
    report.update(weight_verification_wall_s=(time.monotonic_ns()-start)/1e9,
                  original_video_weight_sha256=d.WEIGHTS['video_vae/source/model.safetensors'][1],
                  video_source_objects=len(roles), release_manifest_sha256=d.ROLE_MANIFEST_SHA)
    wrapper = d._private_wrapper(ROOT)
    report['phase'] = 'original_video_cpu_load'
    d._permit(auth)
    start = time.monotonic_ns()
    dev = runner.dev
    model = wrapper.MiniMaxH3VideoVAE(str(d.MODEL / 'video_vae'), device=dev, load_device=t.device('cpu'),
                                      encode_only=False, decode_only=True, trust_remote_code=True).eval()
    report.update(model_weights_loaded=True, wrapper_sha256=d.WRAPPER_SHA,
                  cpu_checkpoint_load_wall_s=(time.monotonic_ns()-start)/1e9)
    mods = d._loaded_bundle(model, 'video_vae', roles, ROOT)
    d._verify_stamps(stamps)
    d._fp32_modules(t, model, t.device('cpu'))
    inner = model.model
    dec = inner.decoder
    blocks = dec.transformer_blocks
    p = mods['parallel'].get_parallel_state()
    need(model.decode_only and not hasattr(inner, 'encoder') and inner.use_vit_decoder and inner.vae_ratio == 16
         and model.config_dict['latent_channels'] == TILE[1] and (inner.decoder_tile_size, inner.clip_length) == (256, 17)
         and len(blocks) == 36 and (blocks[0].attn.heads, blocks[0].attn.dim_head) == (G.heads, G.dim)
         and p.get('sp_size') == p.get('tp_size') == 1 and p.get('sp_enabled') is False,
         'not the original single-card first decoder attention')
    need(t.npu.mem_get_info(0)[0] >= 1 << 30, 'insufficient available 910A memory')
    host = frozen_latent(np)
    need(c64._sha(host) == LATENT_SHA, 'frozen synthetic tile bytes changed')
    report['tile'] = dict(shape=list(TILE), seed=SEED, normalized_input_sha256=LATENT_SHA,
                          origin='synthetic normalized tile; never terminal denoise')
    original_flash = mods['flash'].flash_attn
    hits = []
    entered = []
    class StopAtFirstAttention(Exception):
        pass
    stop = StopAtFirstAttention()
    def mark(module, args):
        need(not entered and module is blocks[0].attn, 'unexpected native block ownership')
        entered.append(True)
    def inspect_attn(q, k, v, causal=False, mask_mod=None, block_sparse=None, aux_tensors=None):
        need(entered == [True] and not hits and causal is False and mask_mod is None and block_sparse is None
             and aux_tensors is None and t.is_autocast_enabled('npu') and t.get_autocast_dtype('npu') == t.float16,
             'non-original first-block FA invocation')
        hits.append(True)
        report['phase'] = 'validate_actual_first_attention'
        with t.autocast('npu', enabled=False):
            _actual_attention(t, runner, q, k, v, report.setdefault('actual_first_attention', {}))
        raise stop
    report['phase'] = 'stage_original_fp32_prefix'
    d._permit(auth)
    with _prefix_on_device(t, model, blocks[0], dev, report):
        latent = t.from_numpy(host).to(dev)
        handle = blocks[0].attn.register_forward_pre_hook(mark)
        stopped = False
        try:
            report['phase'] = 'original_decoder_tile_to_first_attention'
            with d._video_fa(model, mods, inspect_attn), t.autocast('npu', dtype=t.float16):
                # This input is already ONE native 7x16x16 tile. Call the
                # original per-tile decoder incl. post-quant, not decode_base.
                inner.decode(model._denormalize_latent(latent))
        except StopAtFirstAttention as exc:
            need(exc is stop, 'unexpected decoder interruption')
            stopped = True
        finally:
            handle.remove()
    d._verify_stamps(stamps)
    d._permit(auth)
    need(stopped and hits == [True] and entered == [True] and report['actual_first_attention']['sampled_attention_passed'],
         'did not stop at the original first attention')
    report.update(first_decoder_attention_passed=True, original_attention_entries=1, decode_stopped_before_attention_return=True,
                  original_hook_restored=(mods['attention'].flash_attn is original_flash
                                          and mods['flash'].flash_attn is original_flash))
    need(report['original_hook_restored'] and report['prefix_restored_to_cpu'], 'decoder scope did not restore')


def measure(t, npu, lib, c, auth, report, artifact, prior):
    import numpy as np
    need(auth() is True and (G.rows, G.live, G.heads, G.dim) == (1920, 1797, 32, 64), 'unadmitted D64 geometry or lease')
    need(t.npu.mem_get_info(0)[0] >= 1 << 30, 'insufficient D64 workspace')
    report['phase'] = 'load_same_masked_object'
    need(c58._read_pair(c, c58.ROOT, c64.STEM, c64.CORES, c64.CORES) == artifact, 'C58 original object/meta changed')
    obj = c.read_generated(c58.ROOT / artifact['object_path'], 2 << 20, root=c58.ROOT)
    need(c64._sha(obj) == c64.OBJ_SHA, 'same-object identity changed')
    t.npu.reset_peak_memory_stats(0)
    with c.sealed_kernel_object(obj) as (_, path), t.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings('error', message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        need(auth() is True, 'lease expired before one-time registration')
        h = lib.fa910a_register(os.fsencode(path), c64.SYMBOL.encode('ascii'))
        need(bool(h), 'could not register sealed C58 object')
        report['same_object'] = dict(artifact, registered_from_sealed_bytes=True)
        report['phase'] = 'first_fenced_synthetic_all_six'
        first = FencedD64(t, npu, lib, h, auth, initial_qkv=False, label='first_zero_primed_flat_scratch')
        r1 = report['first_synthetic'] = {}
        replay(t, np, first, prior, r1)
        report['phase'] = 'reinitialized_fenced_synthetic_all_six'
        repeat = FencedD64(t, npu, lib, h, auth, initial_qkv=True, label='reinitialized_sentinel_primed_flat_scratch')
        all1 = {x.data_ptr() for x in first.scratch.bases.values()}
        all2 = {x.data_ptr() for x in repeat.scratch.bases.values()}
        need(not all1.intersection(all2) and first.stream == repeat.stream, 'scratch reused or stream changed')
        report['distinct_reinitialized_scratch'] = True
        r2 = report['repeat_synthetic'] = {}
        replay(t, np, repeat, prior, r2)
        need(repeat_exact(r1, r2), 'different scratch changed exact C58 result')
        report['fenced_synthetic_replay_passed'] = True
        del first
        original_prefix(t, npu, np, auth, repeat, report)
        del repeat
    gc.collect()
    t.npu.synchronize()
    report.update(peak_allocated_bytes=t.npu.max_memory_allocated(0), peak_reserved_bytes=t.npu.max_memory_reserved(0))
    need(report['peak_reserved_bytes'] <= MAX_HBM and auth() is True, 'C70 memory or lease bound')
    report['phase'] = 'fenced_d64_and_sampled_first_attention_complete'


def _private_hf(c):
    # Install before importing any model code. The verified launcher supplies a
    # clean offline environment; never inherit or populate a shared HF cache.
    for k, name in (('HF_HOME', 'hf'), ('HF_MODULES_CACHE', 'hf_modules')):
        p = ROOT / name
        need(os.environ.get(k) in (None, str(p)), 'unapproved shared HF cache')
        p.mkdir(mode=0o700, exist_ok=False)
        need(c.private_dir(p), 'nonprivate HF cache')
        os.environ[k] = str(p)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic', required=True, action='store_true')
    parser.parse_args(argv)
    import round43_cases as cases
    import round43_guard as guards
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT, __file__)
    need(cases.CASES['c70'][:3] == ('c70_fenced_decoder_fa', BUDGET, MARGIN)
         and cases.parent('c70') == PARENT and cases.comment('c70') == COMMENT, 'missing distinct C70 preregistration')
    need(c.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN+'\n').encode(), 'wrong one-shot marker')
    c.write_new(ROOT / 'attempt.json', json.dumps(dict(pid=os.getpid(), run_id=RUN)).encode())
    signal.signal(signal.SIGTERM, c.stop_on_term)
    report = dict(schema='h3.convrot.c70_fenced_first_decoder_fa/v1', run_id=RUN, parent=PARENT, issue_comment=COMMENT,
                  completed=False, wall_budget_s=BUDGET, full_clip=False, model_weights_loaded=False,
                  fa_kernel_pins=None, model_precision_approved=False, decoder_enrolled=False, denoiser_forwards=0,
                  model_activations_exported=False, new_object_compiled=False, phase='lease_gate')
    begin = time.monotonic_ns()
    try:
        auth = guards.verified(ROOT, 'c70')
        need(auth() is True, 'C70 lease is not live')
        report['phase'] = 'verify_fenced_control_and_source'
        artifact, prior = prior_control(c.read_generated(c64.ROOT / 'receipt.json', 128 << 10, root=c64.ROOT))
        report.update(c64_receipt_sha256=PRIOR_SHA, c64_layout_failure_claimed=False, c64_ordering_cause_unresolved=True)
        for name, sha in (('c64_fenced_decode_fa.py', C64_SOURCE), ('c58_decode_fa.py', c64.C58_SOURCE),
                          ('fa910a.py', c58.DRIVER_SHA), ('decode_av.py', DECODE_SOURCE)):
            need(c.digest(c.read_small(ROOT / name, 128 << 10, private=True)) == sha, 'staged source identity changed: ' + name)
        _private_hf(c)
        so = c.RUNTIME / 'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
        need(c.digest(c.read_small(so, 4 << 20)) == GOMP_SHA, 'runtime OpenMP identity')
        omp = ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        c.with_checked_runtime(report.setdefault('runtime', {}), c.SDK.resolve(strict=True),
                               lambda t,n,p,k,l,lib: measure(t,n,lib,c,auth,report,artifact,prior))
        need(omp is not None and auth() is True and report['runtime'].get('process_math_modes_restored') is True
             and (time.monotonic_ns()-begin)/1e9 < BUDGET, 'C70 budget or runtime restoration')
        report['completed'] = True
    except (Exception, SystemExit) as exc:
        report.update(error_type=type(exc).__name__, error=str(exc)[:550])
        c.write_new(ROOT / 'private-error.txt', traceback.format_exc().encode()[-9000:])
    report['attempt_wall_s'] = (time.monotonic_ns() - begin) / 1e9
    data = (json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + '\n').encode()
    need(len(data) < 128 << 10, 'oversized C70 receipt')
    c.write_new(ROOT / 'receipt.json', data)
    return int(not report['completed'])


if __name__ == '__main__':
    raise SystemExit(main())
