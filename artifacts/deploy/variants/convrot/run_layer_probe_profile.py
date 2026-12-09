#!/usr/bin/env python3
"""C22: one assembled DiT layer-eval with batched epilogues and fused vector ops.

Same shapes and kernels as C20/C21, but the per-tile quant/pack/dequant is done
as batched tensor ops (one op per projection instead of per tile), the norms use
the fused F.rms_norm, the activation runs in native fp16, and the small-op launch
overhead is measured explicitly. Synthetic weights only; no model, no service.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
import traceback
from pathlib import Path

if __package__:
    from . import run_i8_micro as common
    from . import production_i8_chunked as chunked
    from . import production_i8_core as core
else:
    import run_i8_micro as common
    import production_i8_chunked as chunked
    import production_i8_core as core

RUN_ID = 'layer20261209c23'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
M = 1024
TOKENS = 11378
TILES = (TOKENS + M - 1) // M
F_ATTN_N = 11520
HIDDEN, HEADS, HEAD_DIM, FFN = 5376, 56, 128, 14336
STEPS, BLOCKS = 50, 50
WARMUP, MEASURE = 1, 3
SHAPES = {
    'qkv': {'K': 5376, 'N': 21504, 'BLOCKS': 24, 'kc': 384},
    'out': {'K': 7168, 'N': 5376, 'BLOCKS': 21, 'kc': 128},
    'mlp_up': {'K': 5376, 'N': 28672, 'BLOCKS': 16, 'kc': 384},
    'mlp_down': {'K': 14336, 'N': 5376, 'BLOCKS': 21, 'kc': 128},
}
VAE_WARM_S = 10.02
REPORT = {}


def record(name, data):
    fd = os.open(ROOT / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as handle:
        handle.write(json.dumps(data, sort_keys=True, allow_nan=False) + '\n')


def build_and_register(lib, tik, kind, spec, work):
    name = f'h3_convrot_i8_m{M}_k{spec["K"]}_n{spec["N"]}_b{spec["BLOCKS"]}_kc{spec["kc"]}'
    previous = os.getcwd()
    os.chdir(work)
    try:
        instance, emitted, inputs, outputs = chunked.emit_chunked_kernel(
            tik, M, spec['K'], spec['N'], spec['BLOCKS'], spec['kc'], name)
        common.require(emitted == name, 'emitter_name')
        begin = time.perf_counter()
        instance.BuildCCE(kernel_name=name, inputs=list(inputs), outputs=list(outputs),
                          config={'dump_cce_code': False, 'save_temp_cce_file': True})
        build_s = time.perf_counter() - begin
    finally:
        os.chdir(previous)
    stem = work / 'kernel_meta' / name
    obj = common.read_generated(stem.with_suffix('.o'), 2 << 20, root=ROOT)
    meta = json.loads(common.read_generated(stem.with_suffix('.json'), 65536, root=ROOT))
    sym = common.exact_kernel_metadata(obj, meta, name, block_dim=spec['BLOCKS'])
    with common.sealed_kernel_object(obj) as (_fd, path):
        handle = lib.fa910a_register(os.fsencode(path), sym.encode('ascii'))
    common.require(bool(handle), 'registration_failed')
    return {'name': name, 'handle': handle, 'symbol': sym, 'build_s': build_s}


def measure(torch, torch_npu, plat, tik, llvm, lib):
    global fa
    import fa910a as fa
    fa._LIB = lib
    kernel_dir = ROOT / 'fa_kernels'
    kernel_dir.mkdir(mode=0o700)
    fa._KERNEL_DIR = str(kernel_dir)
    dev = torch.device('npu', 0)
    work = ROOT / 'build-prod'
    work.mkdir(mode=0o700)
    report = REPORT
    report['phase'] = 'build_kernels'
    kernels = {kind: build_and_register(lib, tik, kind, spec, work) for kind, spec in SHAPES.items()}
    report['kernels'] = {k: {'name': v['name'], 'build_s': v['build_s']} for k, v in kernels.items()}
    shapes = {k: core.derive(M, s['K'], s['N'], s['BLOCKS']) for k, s in SHAPES.items()}
    report['phase'] = 'operands'
    dev_w, dev_ws, stacked_y = {}, {}, {}
    for kind, spec in SHAPES.items():
        n = spec['N']
        w_shape = tuple(shapes[kind]['w_gm_shape'])
        y_shape = (TILES,) + tuple(shapes[kind]['y_gm_shape'])
        dev_w[kind] = torch.randint(-63, 63, w_shape, dtype=torch.int8, device=dev)
        dev_ws[kind] = (torch.rand(n, dtype=torch.float32, device=dev) * 0.02 + 0.001)
        stacked_y[kind] = torch.zeros(y_shape, dtype=torch.int32, device=dev)
    aux0 = torch.full((32,), 17, dtype=torch.int8, device=dev)
    aux1 = torch.full((32,), 237, dtype=torch.int8, device=dev)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    common.require(bool(stream.value), 'no_stream')
    report['phase'] = 'small_op_overhead'
    probe_small = torch.randn((HIDDEN,), dtype=torch.float16, device=dev)
    probe_big = torch.randn((M, HIDDEN), dtype=torch.float16, device=dev)
    def op_chain(tensor, reps):
        torch.npu.synchronize()
        begin = time.perf_counter()
        for _ in range(reps):
            tensor = tensor + 1.0
        torch.npu.synchronize()
        return (time.perf_counter() - begin) / reps
    report['small_op_s'] = {'tiny_hidden': op_chain(probe_small, 200),
                            'tile_1024x5376': op_chain(probe_big, 50)}
    del probe_small, probe_big
    report['phase'] = 'fa_kernel'
    _orig_build = fa._build
    def _build_tuned(b, h, n, d, br_cap=128, bc_cap=384, key_seq_limit=None):
        return _orig_build(b, h, n, d, br_cap=br_cap, bc_cap=bc_cap, key_seq_limit=key_seq_limit)
    fa._build = _build_tuned
    begin = time.perf_counter()
    q = torch.randn((1, HEADS, F_ATTN_N, HEAD_DIM), dtype=torch.float16, device=dev) * 0.02
    kk = torch.randn_like(q)
    vv = torch.randn_like(q)
    torch.npu.synchronize()
    out_fa = fa.flash_attention_910a(q, kk, vv)
    torch.npu.synchronize()
    report['fa_build_and_first_s'] = time.perf_counter() - begin
    fa_times = []
    for _ in range(3):
        torch.npu.synchronize()
        begin = time.perf_counter()
        out_fa = fa.flash_attention_910a(q, kk, vv)
        torch.npu.synchronize()
        fa_times.append(time.perf_counter() - begin)
    report['fa_call_s'] = fa_times
    del out_fa

    stats = {'quant': 0.0, 'launch': 0.0, 'dequant': 0.0, 'elem': 0.0, 'launches': 0}

    def int8_proj(x_fp16, kind):
        spec = SHAPES[kind]
        k1, n = spec['K'] // 32, spec['N']
        t = time.perf_counter()
        row_amax = x_fp16.abs().amax(dim=1).clamp_min(1e-6).float()
        quant = (x_fp16.float() / row_amax[:, None]).to(torch.int8)
        if TILES * M > TOKENS:
            quant = torch.cat([quant, torch.zeros((TILES * M - TOKENS, spec['K']), dtype=torch.int8, device=dev)], dim=0)
        stacked = quant.view(TILES, M, k1, 32).permute(0, 2, 1, 3).contiguous()
        stats['quant'] += time.perf_counter() - t
        t = time.perf_counter()
        y = stacked_y[kind]
        for tile in range(TILES):
            rc = lib.fa910a_launch(kernels[kind]['handle'], kernels[kind]['symbol'].encode('ascii'),
                                   spec['BLOCKS'], stacked[tile].data_ptr(), dev_w[kind].data_ptr(),
                                   aux0.data_ptr(), aux1.data_ptr(), y[tile].data_ptr(), stream)
            common.require(rc == 0, 'launch_failed')
        common.require(lib.fa910a_sync(stream) == 0, 'sync_failed')
        stats['launch'] += time.perf_counter() - t
        stats['launches'] += TILES
        t = time.perf_counter()
        acc = y.permute(0, 2, 1, 3).contiguous().view(TILES * M, n)
        scale = row_amax[:TOKENS, None] / 127.0
        result = (acc[:TOKENS].float() * scale * dev_ws[kind][None, :]).to(torch.float16)
        stats['dequant'] += time.perf_counter() - t
        return result

    rms_weight = torch.ones((HIDDEN,), dtype=torch.float16, device=dev)

    def rmsnorm(x):
        return torch.nn.functional.rms_norm(x, (HIDDEN,), rms_weight, 1e-6)

    def layer_eval(hidden, modulation):
        begin = time.perf_counter()
        mark = time.perf_counter()
        norm = rmsnorm(hidden)
        stats['elem'] += time.perf_counter() - mark
        qkv = int8_proj(norm, 'qkv')
        qq = qkv[:, :7168].view(TOKENS, HEADS, HEAD_DIM).transpose(0, 1).unsqueeze(0)
        kq = qkv[:, 7168:14336].view(TOKENS, HEADS, HEAD_DIM).transpose(0, 1).unsqueeze(0)
        vq = qkv[:, 14336:].view(TOKENS, HEADS, HEAD_DIM).transpose(0, 1).unsqueeze(0)
        qp = torch.zeros((1, HEADS, F_ATTN_N, HEAD_DIM), dtype=torch.float16, device=dev)
        kp = torch.zeros_like(qp)
        vp = torch.zeros_like(qp)
        qp[:, :, :TOKENS] = qq
        kp[:, :, :TOKENS] = kq
        vp[:, :, :TOKENS] = vq
        torch.npu.synchronize()
        tfa = time.perf_counter()
        attn = fa.flash_attention_910a(qp, kp, vp)
        torch.npu.synchronize()
        stats['fa'] = stats.get('fa', 0.0) + time.perf_counter() - tfa
        attn = attn[:, :, :TOKENS].transpose(0, 1).reshape(TOKENS, 7168).contiguous()
        out = int8_proj(attn, 'out')
        hidden = hidden + out + modulation[0]
        mark = time.perf_counter()
        norm2 = rmsnorm(hidden)
        stats['elem'] += time.perf_counter() - mark
        up = int8_proj(norm2, 'mlp_up')
        mark = time.perf_counter()
        gate, value = up[:, :FFN], up[:, FFN:]
        act = torch.nn.functional.gelu(gate) * value
        stats['elem'] += time.perf_counter() - mark
        down = int8_proj(act, 'mlp_down')
        hidden = hidden + down + modulation[1]
        stats['total_layer'] = stats.get('total_layer', 0.0) + (time.perf_counter() - begin)
        return hidden

    report['phase'] = 'warmup'
    torch.manual_seed(20261209)
    hidden = (torch.randn((TOKENS, HIDDEN), dtype=torch.float32, device=dev) * 0.02).to(torch.float16)
    modulation = tuple((torch.randn((TOKENS, HIDDEN), dtype=torch.float32, device=dev) * 0.001).to(torch.float16) for _ in range(2))
    for _ in range(WARMUP):
        hidden = layer_eval(hidden, modulation)
        torch.npu.synchronize()
    report['phase'] = 'profile'
    prof_table = None
    profile_times = []
    try:
        from torch_npu.profiler import profile as npu_profile, ProfilerActivity
        with npu_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                         record_shapes=False, profile_memory=False) as prof:
            for _ in range(2):
                torch.npu.synchronize()
                begin = time.perf_counter()
                hidden = layer_eval(hidden, modulation)
                torch.npu.synchronize()
                profile_times.append(time.perf_counter() - begin)
        try:
            prof_table = prof.key_averages().table(sort_by="self_npu_time", row_limit=40)
        except Exception:
            prof_table = prof.key_averages().table(row_limit=40)
        report['profile_times_s'] = profile_times
    except Exception as exc:
        report['profile_error'] = f'{type(exc).__name__}: {exc}'
    if prof_table:
        report['profile_top'] = [line for line in prof_table.splitlines() if line.strip()][:42]
    report['phase'] = 'measure'
    times = []
    for _ in range(MEASURE):
        torch.npu.synchronize()
        begin = time.perf_counter()
        hidden = layer_eval(hidden, modulation)
        torch.npu.synchronize()
        times.append(time.perf_counter() - begin)
    report['layer_eval_s'] = times
    report['layer_eval_median_s'] = sorted(times)[len(times) // 2]
    report['stage_totals_s'] = {'quant': stats['quant'], 'launch': stats['launch'],
                                'dequant': stats['dequant'], 'elementwise': stats['elem'],
                                'fa': stats.get('fa', 0.0), 'launches': stats['launches'],
                                'layers_measured': MEASURE + WARMUP}
    layer = report['layer_eval_median_s']
    clip_core = layer * STEPS * BLOCKS
    report['projection'] = {'layer_eval_s': layer, 'clip_core_s': clip_core,
                            'clip_with_vae_s': clip_core + VAE_WARM_S,
                            'ratio_with_encoder_and_audio': 341.543 / (clip_core + VAE_WARM_S + 8.5)}
    report['peak_allocated_bytes'] = torch.npu.max_memory_allocated(0)
    report['peak_reserved_bytes'] = torch.npu.max_memory_reserved(0)
    report['phase'] = 'complete'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe', action='store_true')
    mode.add_argument('--execute', action='store_true')
    if parser.parse_args().describe:
        print(json.dumps(dict(run_id=RUN_ID, tokens=TOKENS, m_tile=M, tiles=TILES, not_executed=True), sort_keys=True))
        return 0
    common.check_private_runtime_root(ROOT, __file__)
    REPORT.clear()
    REPORT.update(schema='h3.convrot.layer_eval_fused_probe/v1', run_id=RUN_ID, completed=False,
                  tokens=TOKENS, m_tile=M, tiles=TILES, warmup=WARMUP, measure=MEASURE)
    started = time.perf_counter()
    rc = 1
    try:
        common.with_checked_runtime(REPORT, common.SDK, measure)
        REPORT.update(completed=True, phase='complete')
        rc = 0
    except Exception as exc:
        REPORT['error_type'] = type(exc).__name__
        REPORT['error_code'] = common.native_failure_code(exc)
        common.write_new(ROOT / 'traceback.txt', traceback.format_exc().encode(errors='replace')[:8192])
    REPORT['wall_s'] = time.perf_counter() - started
    record('receipt.json', REPORT)
    return rc


if __name__ == '__main__':
    sys.exit(main())
