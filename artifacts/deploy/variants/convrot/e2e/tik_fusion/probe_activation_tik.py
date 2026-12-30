#!/usr/bin/env python3
"""One-command bit-exactness + A/B timing probe for the fused activation TIK kernel.

Runs on ts-58 physical card 0.  It:
  1. builds (or reuses) the six kernels for tile heights {64,1024} x
     K {5376,7168,14336} into a private root and verifies the object/metadata
     ABI before registering anything with the bridge;
  2. for the nine real shapes (M in {64,1024,12992}, K in {5376,7168,14336};
     M=12992 is run as 13 x 1024 rows, with the last block's 704 live rows
     zero-padded to 1024 exactly like block_projections.ResidentProjection)
     compares the current `activation_lane._activation_math`
     against the TIK candidate on every int8 byte and every int32 scale word,
     zero tolerance;
  3. records per-row mismatch counts (so an FTZ/ties problem is localised),
     first mismatching coordinates, input/aux immutability and packed digests;
  4. times current activation_math, current activation_math + pack, and the
     candidate packed output with warm-up plus interleaved repetitions;
  5. writes a JSON receipt (default <root>/activation_tik_receipt.json).

The candidate call includes the contract's predecessor fence and raw-stream
sync per tile, and the output tensor allocation, exactly as a production
wrapper would have to.  Copies, hashing and disassembly are outside timing.

This file is source-only until the lead runs it: importing it does not touch
torch or the device.

Typical invocation (see run_probe.sh):
  ASCEND_RT_VISIBLE_DEVICES=0 python -B probe_activation_tik.py \
      --root /home/<private>/tik_fusion_out --reps 7
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import socket
import statistics
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

K_VALUES = (5376, 7168, 14336)
M_VALUES = (64, 1024, 12992)
TILE = 1024
DEFAULT_BRIDGE = '/home/h3-variants-437-copied-runtime/fa/libfa910a.so'
DEFAULT_SDK = '/usr/local/Ascend/cann-9.2.0'

# Rows 0..7 of the C160 input generator (first tile only for M>8).  If the
# candidate differs on hardware these labels say which physical case it is.
EDGE_ROWS = {
    0: '+0.0', 1: '-0.0', 2: '+1e-38 (subnormal)', 3: '-1e-38 (subnormal)',
    4: 'bf16max*0.5', 5: 'linspace(-1,1)', 6: 'bf16 tie 0x3f808000',
    7: '-bf16 tie 0x3f808000',
}

# Baseline (activation_lane) digests recorded by C160 for the SCC-shaped C160
# input generator, first up to two tiles per logical shape.  Used only as a
# diagnostic cross-check that this probe reproduces the historical baseline;
# it is not a gate on the candidate.
C160_BASELINE = {
    '64x5376': [('7159fcddcce3211af00843cb32a312019b70451e91b897b2a1e308a1ac972e9c',
                 '3827bbded6b3d064f234684db59be2b4217f5416171f92d377903faa63b4d16f')],
    '64x7168': [('645c1007bdab502935f0af79cada9a4a8928bd17e978e8dd94b73bbb77563c6c',
                 '3775dd6d06423bcda26f01e23c7e7fe5c5ebd3b8ffd9b4f19ce7c0732ddf8e0f')],
    '64x14336': [('57263f463711704210ec69f04db98c5661c8d915ece7ae56d73f7ab21fd6cbd5',
                  '7d9db5f971c5e3e5f0c5d675e172949fa58772507a16f82b52401682818db83e')],
    '1024x5376': [('395dea2a55619ad5dbaf9cbaf396d8d33a0ccaee24f99598f49349e949552930',
                   '9454eb9cd9543c81774e06208d7c8750884ccb24b92b2d44c15c43933eb6a1ab')],
    '1024x7168': [('30b5a72c81edaeea799e4c0f1f6c3c7f3f31dc38d0bf652fcd967ca34203ea8b',
                   '439b5178a69eb532314babd7190e70cd5fbe0b0a89a4bb5fce018a200ec816dc')],
    '1024x14336': [('b17eb7190cc344aebee897adf6917e86ab2a32062ea1594097d60af81393d790',
                    '55e36776de200e94251feac7599f816ff49acac1b1220315bdd119d0c90a85d5')],
    '12992x5376': [('8e7521e87fedd0a87799a9ee544b79db00c407ca1c293cd2aa651b30c45f07c6',
                    '7d9fbccf5690c15b96d4e2475b0ba06b3e03a19f84db001f4eeed7129dbc455b'),
                   ('59c8a0c2f1d5d58f474cc52b072918a69da949eda369998fa01a045ff305fc15',
                    '48f256f8f470c65200c9786a263b6e2f17cd32e20b9401afa252e44c9cecac64')],
    '12992x7168': [('f7cc777f480e785c30fba263b1888facea3d381c60746418e8b44088aff38445',
                    'e71224ab37184de38f6c292d249c69fe506b4d9ffb0cb1f25b6d0b30ac29a393'),
                   ('2303547f57d743e27af22605616d8f0040c53bc4553b1a98dfea0ceaa34608f7',
                    'a7c6eb3965f8c62d205d4d8d437cd932e8b3583a5559a83db99961bddb513c74')],
    '12992x14336': [('80a7e9759cd78f910ef493a2dce7050f5707b4697576ebfa1b40274bd042b4e2',
                     'dfce5486431d618619161f2a7d97d0810f608b56c7c4a8dd4a6484810ca93248'),
                    ('d87af4e5ec3549431a3278d53e97058bb4d66f72fc8ae5e0dd50ddb6b3524f85',
                     'bf50e6e759cbdb02a33ac2d674b33335f97ab467fd5a0045f0ae97540fc39629')],
}


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _hash_numpy(a):
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def tiles_for(m, tile=TILE):
    """Mirror block_projections.ResidentProjection's tiling and padding.

    Returns (start, live_rows, run_rows, pad_rows).  Shapes no larger than one
    tile run at their own height (the 64-row kernel is timed/checked that
    way); a partial tail of a multi-tile shape is zero-padded to the full
    1024-row tile before the activation math, as production does.
    """
    if m <= tile:
        return [(0, m, m, 0)]
    out = []
    for s in range(0, m, tile):
        live = min(tile, m - s)
        out.append((s, live, tile, tile - live))
    return out


def _resolve_e2e(explicit):
    if explicit:
        return Path(explicit).resolve()
    # probe_activation_tik.py lives in .../convrot/e2e/tik_fusion in the repo,
    # and may be staged flat next to activation_lane.py in a private root.
    for cand in (HERE, HERE.parent):
        if (cand / 'activation_lane.py').is_file():
            return cand
    raise SystemExit('cannot find activation_lane.py; pass --e2e-dir')


def _make_inputs_cpu(torch, m, k):
    """Exact C160 input generator (so baseline digests can be cross-checked)."""
    g = torch.Generator(device='cpu').manual_seed(20261210 + 97 * m + k)
    x = torch.randn((m, k), generator=g, dtype=torch.float32)
    edge = [
        torch.zeros(k, dtype=torch.float32),
        torch.full((k,), -0.0, dtype=torch.float32),
        torch.full((k,), 1e-38, dtype=torch.float32),
        torch.full((k,), -1e-38, dtype=torch.float32),
        torch.full((k,), float.fromhex('0x1.fep+127'), dtype=torch.float32) * 0.5,
        torch.linspace(-1.0, 1.0, k, dtype=torch.float32),
    ]
    tie = torch.full((k,), 0x3F808000, dtype=torch.int32).view(torch.float32)
    edge.append(tie)
    edge.append(-tie)
    for i, row in enumerate(edge):
        if i < m:
            x[i] = row
    return x


def _load_bridge(path):
    lib = ctypes.CDLL(str(path))
    cv = ctypes.c_void_p
    lib.fa910a_init.argtypes = [ctypes.c_int]
    lib.fa910a_init.restype = ctypes.c_int
    lib.fa910a_register.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.fa910a_register.restype = cv
    lib.fa910a_launch.argtypes = [cv, ctypes.c_char_p, ctypes.c_uint32] + [cv] * 6
    lib.fa910a_launch.restype = ctypes.c_int
    lib.fa910a_sync.argtypes = [cv]
    lib.fa910a_sync.restype = ctypes.c_int
    return lib


def _validate_operands(torch, npu, tensors, shapes, dtypes):
    extents = []
    for t, shape, dt in zip(tensors, shapes, dtypes, strict=True):
        if (t.device.type not in ('npu', 'privateuseone') or t.device.index != 0
                or t.dtype != dt or tuple(t.shape) != tuple(shape)
                or not t.is_contiguous()):
            # A row slice of a larger tensor has a nonzero storage_offset;
            # data_ptr() already includes it and the alignment check below is
            # what the raw kernel actually needs.
            raise ValueError('bad operand %r %s %s' % (t.shape, t.dtype, t.device))
        p = t.data_ptr()
        end = p + t.numel() * t.element_size()
        if p <= 0 or p % 32 or any(not (end <= lo or hi <= p) for lo, hi in extents):
            raise ValueError('unaligned or overlapping operand')
        extents.append((p, end))


def _record_launcher(lib, rec):
    handle = lib.fa910a_register(os.fsencode(rec['object']), rec['symbol'].encode('ascii'))
    if not handle:
        raise RuntimeError('fa910a_register failed for %s' % rec['name'])
    return handle


def _launch(lib, handle, symbol_b, blocks, stream, pack, x_tile, aux0, aux1):
    """Enqueue one raw kernel launch on the current torch stream (no sync)."""
    ptrs = [ctypes.c_void_p(t.data_ptr()) for t in (x_tile, aux0, aux1, pack[0], pack[1])]
    rc = lib.fa910a_launch(handle, symbol_b, blocks, *ptrs, stream)
    if rc != 0:
        raise RuntimeError('fa910a_launch rc=%d' % rc)


def _summarize(samples):
    totals = [sum(x) for x in samples]
    n = len(samples[0]) if samples else 0
    per_tile = ([statistics.median(col) for col in zip(*samples)] if samples else [])
    return {
        'per_rep_totals_s': totals,
        'median_s': statistics.median(totals),
        'min_s': min(totals),
        'max_s': max(totals),
        'tiles': n,
        'median_per_call_ms': (statistics.median(totals) / n * 1000.0) if n else None,
        'per_tile_median_s': per_tile,
    }


def run_probe(args, receipt):
    root = Path(args.root).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    e2e = _resolve_e2e(args.e2e_dir)
    if str(e2e) not in sys.path:
        sys.path.insert(0, str(e2e))
    import build_activation_tik as build  # noqa: E402

    receipt['sources'] = {p.name: sha_file(p) for p in (
        HERE / 'activation_tik.py', HERE / 'build_activation_tik.py',
        HERE / 'probe_activation_tik.py') if p.is_file()}
    for name in ('activation_lane.py', 'activation910a.py'):
        p = e2e / name
        if p.is_file():
            receipt['sources'][name] = sha_file(p)
    receipt['input_edge_rows'] = {str(k): v for k, v in EDGE_ROWS.items()}
    receipt['input_note'] = (
        'C160 generator: rows 0..7 are the edge rows above, the rest are CPU '
        'randn(20261210+97*M+K); for M=12992 the edge rows are in tile 0 only')

    # ---- device/runtime guards -------------------------------------------
    receipt['phase'] = 'import_torch'
    import torch
    import torch_npu  # noqa: F401
    import numpy as np
    receipt['runtime'] = {'torch': str(torch.__version__),
                          'torch_npu': str(torch_npu.__version__),
                          'python': sys.version.split()[0],
                          'hostname': socket.gethostname(),
                          'pid': os.getpid()}
    if torch.npu.device_count() != 1:
        raise RuntimeError('expected exactly one visible device, got %d'
                           % torch.npu.device_count())
    torch.npu.set_device(0)
    if torch.npu.get_device_name(0) != 'Ascend910A':
        raise RuntimeError('not an Ascend910A: %s' % torch.npu.get_device_name(0))
    matmul, conv = torch.npu.matmul, torch.npu.conv
    receipt['original_math_modes'] = {
        'matmul_allow_hf32': bool(matmul.allow_hf32),
        'conv_allow_hf32': bool(conv.allow_hf32),
        'jit_compile_false': bool(torch.npu.is_jit_compile_false()),
    }
    matmul.allow_hf32 = False
    conv.allow_hf32 = False
    torch.npu.set_compile_mode(jit_compile=False)
    if (torch.npu.matmul.allow_hf32 or torch.npu.conv.allow_hf32
            or not torch.npu.is_jit_compile_false()
            or torch.is_autocast_enabled('npu')):
        raise RuntimeError('could not force HF32/JIT/autocast off')
    torch.npu.set_option({'ACL_PRECISION_MODE': 'must_keep_origin_dtype'})
    context = torch.empty((32,), dtype=torch.int8, device='npu:0')
    torch.npu.synchronize()
    receipt['device'] = 'Ascend910A/physical0'

    # ---- build (CPU compile, no NPU work) --------------------------------
    receipt['phase'] = 'build_kernels'
    report = build.build_all(root, force=args.rebuild, disasm=not args.no_disasm,
                             sdk=args.sdk, quiet=args.quiet,
                             allow_build=not args.skip_build)
    receipt['build'] = {name: {k: v for k, v in rec.items() if k != 'disasm'}
                        for name, rec in report['kernels'].items()}
    receipt['disasm'] = {name: rec.get('disasm') for name, rec in report['kernels'].items()
                         if rec.get('disasm') is not None}
    recs = report['kernels']
    by_shape = {(rec['m'], rec['k']): rec for rec in recs.values()}

    # ---- bridge + registration -------------------------------------------
    receipt['phase'] = 'bridge'
    lib = _load_bridge(args.bridge)
    if lib.fa910a_init(0) != 0:
        raise RuntimeError('fa910a_init failed')
    handles = {}
    for (m, k) in build.required_shapes():
        rec = by_shape[(m, k)]
        handles[(m, k)] = (rec, _record_launcher(lib, rec))
    receipt['bridge'] = {'path': str(args.bridge), 'sha256': sha_file(args.bridge),
                         'registered': len(handles)}
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if not stream.value:
        raise RuntimeError('no current NPU stream')

    import activation_lane as lane

    def candidate_call(m, k, x_tile, aux0, aux1, validate=False):
        rec, handle = handles[(m, k)]
        packed = torch.empty((k // 32, m, 32), dtype=torch.int8, device='npu:0')
        scales = torch.empty((m,), dtype=torch.float32, device='npu:0')
        if validate:
            _validate_operands(torch, torch_npu,
                               (x_tile, aux0, aux1, packed, scales),
                               ((m, k), (32,), (32,), (k // 32, m, 32), (m,)),
                               (torch.float32, torch.int8, torch.int8,
                                torch.int8, torch.float32))
        torch.npu.synchronize()  # fence predecessor torch work before raw launch
        _launch(lib, handle, rec['symbol'].encode('ascii'), rec['block_dim'], stream,
                (packed, scales), x_tile, aux0, aux1)
        if lib.fa910a_sync(stream) != 0:
            raise RuntimeError('fa910a_sync failed')
        return packed, scales

    def time_sequence(fns):
        per_tile = []
        for fn in fns:
            torch.npu.synchronize()  # pre-sync outside the timed window
            t0 = time.perf_counter()
            out = fn()
            dt = time.perf_counter() - t0
            per_tile.append(dt)
            del out
        return per_tile

    def baseline_math_fn(x_tile):
        def fn():
            q, s = lane._activation_math(torch, x_tile)
            torch.npu.synchronize()
            return q, s
        return fn

    def baseline_pack_fn(x_tile, m, k):
        def fn():
            q, s = lane._activation_math(torch, x_tile)
            packed = q.view(m, k // 32, 32).transpose(0, 1).contiguous()
            torch.npu.synchronize()
            return packed, s
        return fn

    def candidate_fn(x_tile, m, k, aux0, aux1):
        def fn():
            return candidate_call(m, k, x_tile, aux0, aux1, validate=False)
        return fn

    aux0 = torch.full((32,), 17, dtype=torch.int8, device='npu:0')
    aux1 = torch.full((32,), -19, dtype=torch.int8, device='npu:0')
    aux0_cpu = np.full((32,), 17, dtype=np.int8)
    aux1_cpu = np.full((32,), -19, dtype=np.int8)
    receipt['aux_expected'] = {'act_aux0_gm': 17, 'act_aux1_gm': -19}

    receipt['phase'] = 'probe_shapes'
    receipt['shapes'] = {}
    all_exact = True
    zero_tail = {}
    with torch.inference_mode():
        for k in K_VALUES:
            for m in M_VALUES:
                key = '%dx%d' % (m, k)
                tiles = tiles_for(m)
                shape_rec = {
                    'm': m, 'k': k, 'exact': False,
                    # `tiles` keeps the v1 [row_start, rows_run] shape; the
                    # richer per-tile padding plan is in `tile_plan`.
                    'tiles': [[s, run] for s, live, run, pad in tiles],
                    'tile_plan': [{'start': s, 'live_rows': live, 'run_rows': run,
                                   'pad_rows': pad} for s, live, run, pad in tiles],
                    'padded_to_tile': bool(any(pad for _, _, _, pad in tiles)),
                }
                receipt['shapes'][key] = shape_rec
                try:
                    receipt['phase'] = 'shape_' + key
                    x_cpu = _make_inputs_cpu(torch, m, k)
                    input_sha = _hash_numpy(x_cpu.numpy())
                    x = x_cpu.to('npu:0').contiguous()
                    del x_cpu
                    torch.npu.synchronize()
                    blocks = []
                    for start, live, rows, pad in tiles:
                        block = x[start:start + live]
                        if pad:
                            # Same call as block_projections.ResidentProjection.
                            block = torch.nn.functional.pad(block, (0, 0, 0, pad))
                        if (not block.is_contiguous() or block.dtype != torch.float32
                                or tuple(block.shape) != (rows, k)):
                            raise RuntimeError('bad input block %r' % (tuple(block.shape),))
                        blocks.append(block)

                    h_q_base = hashlib.sha256()
                    h_q_cand = hashlib.sha256()
                    h_s_base = hashlib.sha256()
                    h_s_cand = hashlib.sha256()
                    h_pack_base = hashlib.sha256()
                    h_pack_cand = hashlib.sha256()
                    q_bytes = q_mismatch = s_words = s_mismatch = 0
                    tile_digests = []
                    for ti, ((start, live, rows, pad), x_tile) in enumerate(zip(tiles, blocks)):
                        q_ref, s_ref = lane._activation_math(torch, x_tile)
                        torch.npu.synchronize()
                        # candidate validation call (outside timing)
                        packed, s_cand = candidate_call(rows, k, x_tile, aux0, aux1,
                                                        validate=True)
                        q_ref_cpu = q_ref.detach().cpu().contiguous().numpy()
                        s_ref_cpu = s_ref.detach().cpu().contiguous().numpy()
                        packed_cpu = packed.detach().cpu().contiguous().numpy()
                        s_cand_cpu = s_cand.detach().cpu().contiguous().numpy()
                        q_cand_cpu = np.ascontiguousarray(
                            packed_cpu.transpose(1, 0, 2).reshape(rows, k))
                        q_ref_u8 = q_ref_cpu.view(np.uint8)
                        q_cand_u8 = q_cand_cpu.view(np.uint8)
                        diff = q_ref_u8 != q_cand_u8
                        s_ref_u32 = s_ref_cpu.view(np.uint32)
                        s_cand_u32 = s_cand_cpu.view(np.uint32)
                        sdiff = s_ref_u32 != s_cand_u32
                        nq = int(np.count_nonzero(diff))
                        ns = int(np.count_nonzero(sdiff))
                        q_bytes += q_ref_u8.size
                        q_mismatch += nq
                        s_words += s_ref_u32.size
                        s_mismatch += ns
                        base_q_sha = sha_bytes(q_ref_cpu.tobytes())
                        base_s_sha = sha_bytes(s_ref_cpu.tobytes())
                        cand_q_sha = sha_bytes(q_cand_cpu.tobytes())
                        cand_s_sha = sha_bytes(s_cand_cpu.tobytes())
                        pack_base = np.ascontiguousarray(
                            q_ref_cpu.reshape(rows, k // 32, 32).transpose(1, 0, 2))
                        pack_base_sha = sha_bytes(pack_base.tobytes())
                        pack_cand_sha = sha_bytes(packed_cpu.tobytes())
                        h_pack_base.update(pack_base.tobytes())
                        h_pack_cand.update(packed_cpu.tobytes())
                        # Logical-shape digests cover the live rows only; the
                        # packed digest covers every block incl. zero-padded
                        # rows because that is what the GEMM consumes.
                        h_q_base2 = q_ref_cpu[:live].tobytes()
                        h_q_cand2 = q_cand_cpu[:live].tobytes()
                        h_s_base2 = s_ref_cpu[:live].tobytes()
                        h_s_cand2 = s_cand_cpu[:live].tobytes()
                        h_q_base.update(h_q_base2)
                        h_q_cand.update(h_q_cand2)
                        h_s_base.update(h_s_base2)
                        h_s_cand.update(h_s_cand2)
                        td = {
                            'tile': ti, 'row_start': start, 'rows': rows,
                            'live_rows': live, 'pad_rows': pad,
                            'baseline_q_sha256': base_q_sha,
                            'baseline_s_sha256': base_s_sha,
                            'candidate_q_sha256': cand_q_sha,
                            'candidate_s_sha256': cand_s_sha,
                            'baseline_packed_sha256': pack_base_sha,
                            'candidate_packed_sha256': pack_cand_sha,
                            'q_byte_mismatches': nq, 'scale_word_mismatches': ns,
                        }
                        if nq:
                            row_counts = diff.sum(axis=1)
                            bad_rows = np.nonzero(row_counts)[0][:16]
                            td['mismatch_by_row'] = [
                                {'row': int(r), 'count': int(row_counts[r])} for r in bad_rows]
                            first = np.argwhere(diff)[:8]
                            td['first_q_mismatches'] = [
                                {'row': int(r), 'col': int(c),
                                 'baseline': int(q_ref_cpu[r, c]),
                                 'candidate': int(q_cand_cpu[r, c])} for r, c in first]
                        if ns:
                            idx = np.nonzero(sdiff)[0][:8]
                            td['first_scale_mismatches'] = [
                                {'row': int(i),
                                 'baseline_bits': '0x%08x' % int(s_ref_u32[i]),
                                 'candidate_bits': '0x%08x' % int(s_cand_u32[i]),
                                 'baseline_value': float(s_ref_cpu[i]),
                                 'candidate_value': float(s_cand_cpu[i])} for i in idx]
                        if pad:
                            # Production pads a copy of the 704-row tail to 1024.
                            # The padded 1024-row comparison above is the
                            # production gate; the unpadded 704-row call below
                            # is an extra independence check (best effort).
                            rec = {
                                'start': start, 'live_rows': live, 'pad_rows': pad,
                                'full_pad_exact': bool(nq == 0 and ns == 0),
                                'live_rows_exact': bool(
                                    not diff[:live].any() and not sdiff[:live].any()),
                                'pad_rows_q_all_zero': bool(not q_cand_cpu[live:].any()),
                                'pad_rows_scale_bits_all_floor': bool(
                                    np.all(s_cand_u32[live:] == np.uint32(0x0DA24260))),
                                # v1-compatible aliases
                                'pad_rows_704_1024_q_all_zero': bool(
                                    not q_cand_cpu[live:].any()),
                                'pad_rows_704_1024_scale_bits_all_floor': bool(
                                    np.all(s_cand_u32[live:] == np.uint32(0x0DA24260))),
                            }
                            try:
                                q_tail, s_tail = lane._activation_math(
                                    torch, x[start:start + live])
                                torch.npu.synchronize()
                                q_tail_cpu = q_tail.detach().cpu().contiguous().numpy()
                                s_tail_cpu = s_tail.detach().cpu().contiguous().numpy()
                                rec.update(
                                    unpadded_tail_matches_padded_baseline=bool(
                                        np.array_equal(q_tail_cpu.view(np.uint8),
                                                       q_ref_cpu[:live].view(np.uint8))
                                        and np.array_equal(s_tail_cpu.view(np.uint32),
                                                           s_ref_u32[:live])),
                                    unpadded_tail_matches_candidate_live=bool(
                                        np.array_equal(q_tail_cpu.view(np.uint8),
                                                       q_cand_cpu[:live].view(np.uint8))
                                        and np.array_equal(s_tail_cpu.view(np.uint32),
                                                           s_cand_u32[:live])),
                                    unpadded_tail_q_sha256=sha_bytes(
                                        q_tail_cpu.tobytes()))
                                del q_tail, s_tail, q_tail_cpu, s_tail_cpu
                            except Exception as exc:  # noqa: BLE001
                                rec['unpadded_tail_error'] = '%s: %s' % (
                                    type(exc).__name__, str(exc)[:400])
                            zero_tail[str(k)] = rec
                        tile_digests.append(td)

                    # C160 baseline cross-check (first up to two tiles).
                    exp = C160_BASELINE.get(key, [])
                    c160_ok = None
                    if exp:
                        c160_ok = True
                        for i, (eq, es) in enumerate(exp):
                            if i >= len(tile_digests):
                                break
                            if (tile_digests[i]['baseline_q_sha256'] != eq
                                    or tile_digests[i]['baseline_s_sha256'] != es):
                                c160_ok = False
                    shape_rec.update(
                        exact=bool(q_mismatch == 0 and s_mismatch == 0),
                        q_bytes_compared=q_bytes,
                        q_byte_mismatches=q_mismatch,
                        scale_words_compared=s_words,
                        scale_word_mismatches=s_mismatch,
                        q_sha256_baseline=h_q_base.hexdigest(),
                        q_sha256_candidate=h_q_cand.hexdigest(),
                        scale_sha256_baseline=h_s_base.hexdigest(),
                        scale_sha256_candidate=h_s_cand.hexdigest(),
                        packed_sha256_baseline=h_pack_base.hexdigest(),
                        packed_sha256_candidate=h_pack_cand.hexdigest(),
                        c160_baseline_match=c160_ok,
                        tile_digests=tile_digests,
                    )
                    all_exact &= bool(shape_rec['exact'])

                    # Input/aux immutability (outside timing).
                    after_sha = _hash_numpy(x.detach().cpu().contiguous().numpy())
                    aux_ok = (_hash_numpy(aux0.detach().cpu().contiguous().numpy()) == _hash_numpy(aux0_cpu)
                              and _hash_numpy(aux1.detach().cpu().contiguous().numpy()) == _hash_numpy(aux1_cpu))
                    shape_rec.update(input_sha256=input_sha, input_unchanged=after_sha == input_sha,
                                     aux_unchanged=bool(aux_ok))

                    # Timing: warm-up + interleaved repetitions.
                    if not args.no_timing:
                        receipt['phase'] = 'timing_' + key
                        variant_fns = {
                            'baseline_activation_math': [
                                baseline_math_fn(xt) for xt in blocks],
                            'baseline_with_pack': [
                                baseline_pack_fn(xt, run, k)
                                for (_, _, run, _), xt in zip(tiles, blocks)],
                            'candidate_packed': [
                                candidate_fn(xt, run, k, aux0, aux1)
                                for (_, _, run, _), xt in zip(tiles, blocks)],
                        }
                        samples = {name: [] for name in variant_fns}
                        for _ in range(args.warmup):
                            for name, fns in variant_fns.items():
                                time_sequence(fns)
                        for rep in range(args.reps):
                            order = (list(variant_fns) if rep % 2 == 0
                                     else list(reversed(list(variant_fns))))
                            for name in order:
                                samples[name].append(time_sequence(variant_fns[name]))
                        timing = {name: _summarize(s) for name, s in samples.items()}
                        b_math = timing['baseline_activation_math']['median_s']
                        b_pack = timing['baseline_with_pack']['median_s']
                        c_med = timing['candidate_packed']['median_s']
                        timing['speedup_vs_activation_math'] = b_math / c_med if c_med else None
                        timing['speedup_vs_with_pack'] = b_pack / c_med if c_med else None
                        timing['reps'] = args.reps
                        timing['warmup'] = args.warmup
                        timing['note'] = (
                            'host submit+sync per tile, one device synchronize after each '
                            'call for both paths; candidate also includes per-tile '
                            'predecessor fence, output allocation and raw-stream sync; '
                            'copies/hashes excluded')
                        shape_rec['timing'] = timing
                    del x, blocks
                    if hasattr(torch.npu, 'empty_cache'):
                        torch.npu.empty_cache()
                except Exception as exc:  # noqa: BLE001
                    shape_rec['error'] = '%s: %s' % (type(exc).__name__, str(exc)[:800])
                    shape_rec['traceback'] = traceback.format_exc()[-4000:]
                    all_exact = False
                    receipt['shapes'][key] = shape_rec
                    try:
                        del x, blocks
                    except Exception:  # noqa: BLE001
                        pass
                    continue
    receipt['zero_tail_checks'] = zero_tail
    receipt['all_exact'] = bool(
        all_exact and len(zero_tail) == len(K_VALUES) and all(
            v.get('full_pad_exact') and v.get('live_rows_exact')
            and v.get('pad_rows_q_all_zero')
            and v.get('pad_rows_scale_bits_all_floor')
            for v in zero_tail.values()))
    receipt['kernels_built'] = len(recs)
    receipt['production_tiling_note'] = {
        'current_path': (
            'block_projections.ResidentProjection pads a short tail to M=1024 '
            'with zeros before lane._activation_math and packs with '
            'q.view(M,K//32,32).transpose(0,1).contiguous(); 13 launches per '
            'projection at M=1024.'),
        'probe_12992': (
            'mirrors block_projections.ResidentProjection: 13 x 1024-row blocks '
            'with the last block zero-padded from 704 to 1024 rows. '
            'zero_tail_checks additionally compares the 704 live rows against an '
            'unpadded baseline call and verifies the 320 padded rows are all-zero '
            'q with floor scale bits. Logical-shape q/scale digests cover live '
            'rows only; packed digests include the padded rows the GEMM sees.'),
        'production_total_estimate': (
            'the 12992xK timing.median_s is the 13-block production total; its '
            'per-tile median should match the 1024xK entry.'),
    }
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='tik_fusion_out',
                    help='private build/receipt root (default ./tik_fusion_out)')
    ap.add_argument('--e2e-dir', default=None,
                    help='directory holding activation_lane.py (default auto)')
    ap.add_argument('--json', default=None,
                    help='receipt path (default <root>/activation_tik_receipt.json)')
    ap.add_argument('--bridge', default=DEFAULT_BRIDGE)
    ap.add_argument('--sdk', default=os.environ.get('SDK', DEFAULT_SDK))
    ap.add_argument('--reps', type=int, default=7)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--skip-build', action='store_true',
                    help='require cached objects instead of compiling')
    ap.add_argument('--no-timing', action='store_true')
    ap.add_argument('--no-disasm', action='store_true')
    ap.add_argument('--build-only', action='store_true',
                    help='compile kernels and exit (no torch, no device)')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    root = Path(a.root).resolve()
    receipt = {
        'schema': 'h3.act_tik.probe/v2',
        'phase': 'start',
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'command': sys.argv,
        'contract': 'zero-tolerance int8 bytes and int32 scale words; nine real shapes',
        'production_admitted': False,
    }
    if a.build_only:
        import build_activation_tik as build
        report = build.build_all(root, force=a.rebuild, disasm=not a.no_disasm,
                                 sdk=a.sdk, quiet=a.quiet)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    try:
        run_probe(a, receipt)
        receipt['phase'] = 'complete'
        code = 0 if receipt.get('all_exact') else 1
    except Exception as exc:  # noqa: BLE001
        receipt['error'] = '%s: %s' % (type(exc).__name__, str(exc)[:1200])
        receipt['traceback'] = traceback.format_exc()[-8000:]
        receipt['all_exact'] = False
        code = 1
    finally:
        try:
            import torch
            if 'original_math_modes' in receipt:
                o = receipt['original_math_modes']
                torch.npu.matmul.allow_hf32 = o['matmul_allow_hf32']
                torch.npu.conv.allow_hf32 = o['conv_allow_hf32']
                torch.npu.set_compile_mode(jit_compile=not o['jit_compile_false'])
                receipt['math_modes_restored'] = (
                    torch.npu.matmul.allow_hf32 == o['matmul_allow_hf32']
                    and torch.npu.conv.allow_hf32 == o['conv_allow_hf32']
                    and torch.npu.is_jit_compile_false() == o['jit_compile_false'])
        except Exception:  # noqa: BLE001
            pass
    receipt['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    receipt['exit_code'] = code
    out_path = Path(a.json) if a.json else root / 'activation_tik_receipt.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n')
    if not a.quiet:
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    print('RECEIPT ' + str(out_path), file=sys.stderr)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
