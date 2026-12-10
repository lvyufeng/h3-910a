#!/usr/bin/env python3
"""C32: one ts-58/card0 A/B/A, not a model run or a kernelevent measurement.

Stage SOURCES flat, mode 0600, into the fresh owner-private ROOT. A controller
with the live 40-min ts-58 lease must supply the #30 execution-gate.json using
run_i8_micro.checked_handoff's schema, SCOPE, RUN_ID and all source SHA256s.
After verifying occupancy, refresh its boot-clock anchor immediately before:

  umask 077; timeout -k 10s 300s /usr/bin/python3 -B -s bench_packed_qkv.py --one-attempt --repeat-m1024

The optional second size repeats one real M16 accumulator on device. Only
bounded JSON leaves the host. A marker without a receipt is NOT retryable.
"""
import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import signal
import socket
import statistics
import sys
import time
import warnings

RUN_ID = 'e2e20261210c32'
SCOPE = 'convrot_ts58_card0_packed_qkv_epilogue'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
SOURCES = ('bench_packed_qkv.py', 'packed_epilogue.py', 'run_ckquant.py',
           'ck_activation_contract.py', 'ck_epilogue_contract.py', 'ck_projection_model.py',
           'run_real_qkv.py', 'real_qkv.py', 'real_qkv_inputs.py', 'run_qkv_slab.py',
           'run_i8_micro.py', 'qkv_i8_slab.py', 'qkv_i8_fixture.py')
START = 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7576802556'
C02_RECEIPT = 'a6c9d2afa048a11040b04379bff085b66f74e63bedb42f618fdf5d1c8ae1a2e1'
CANN = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
M, K, N = 16, 5376, 21504
REPS = 5


class Refusal(ValueError):
    """Fixed diagnostic codes safe for the bounded receipt."""


def require(ok, code):
    if not ok:
        raise Refusal(code)


def sha(raw):
    return sha256(raw).hexdigest()


def record(common, name, payload):
    raw = (json.dumps(payload, sort_keys=True, allow_nan=False) + '\n').encode()
    require(len(raw) < 32768, 'receipt_size_limit')
    common.write_new(ROOT / name, raw)


def bootstrap(repeat):
    # Only stdlib before exec; /usr/bin/python3 on ascend58 may be Python 3.7.
    require((platform.system(), platform.machine(), socket.gethostname(), sys.byteorder) ==
            ('Linux', 'aarch64', 'ascend58', 'little'), 'wrong_host')
    require(Path.cwd() == ROOT == ROOT.resolve() == Path(__file__).resolve().parent and
            ROOT.stat().st_uid == os.geteuid() and ROOT.stat().st_mode & 0o7777 == 0o700,
            'wrong_private_root')
    # run_i8_micro uses 3.8+ syntax. First switch interpreters using only
    # stdlib; do not import any project helper in the system interpreter.
    venv = Path('/home/h3-variants-21-cpython-20261130/venv')
    if Path(sys.prefix) != venv:
        py = str(venv / 'bin/python')
        os.execv(py, [py, '-s', '-B', str(ROOT / SOURCES[0]), '--one-attempt'] +
                 (['--repeat-m1024'] if repeat else []))
    import run_i8_micro as common
    require(Path(common.__file__).resolve() == ROOT / 'run_i8_micro.py' and
            not any(os.environ.get(k) for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LD_PRELOAD',
                                                 'ASCEND_CUSTOM_OPP_PATH')), 'inherited_worker_or_sdk')
    require(not any(os.path.lexists(ROOT / n) for n in ('launcher-started', 'attempt.json',
                'receipt.json', 'private-error.txt')), 'existing_attempt_do_not_replay')
    pins = {n: sha(common.read_small(ROOT / n, common.SOURCE_LIMIT, private=True)) for n in SOURCES}
    gate = json.loads(common.read_small(ROOT / 'execution-gate.json', 8192, private=True))
    sdk = common.SDK
    require(gate['start_comment'] == START and sha(common.read_small((sdk / 'set_env.sh').resolve(),
            common.SOURCE_LIMIT)) == gate['cann_env_sha256'] == CANN, 'start_or_sdk_changed')
    now = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    common.checked_handoff(gate, boot_id=common.BOOT.read_text().strip(), now_ns=now,
                           source_hashes=pins, scope=SCOPE, run_id=RUN_ID, sources=SOURCES)
    require(now - gate['clock']['target_boottime_ns'] < 30 * common.NS, 'handoff_older_than_30s')
    os.umask(0o077)
    env = dict(common.GUARDS, PATH='/usr/bin:/bin', LC_ALL='C', PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
               TBE_PARALLEL_COMPILER='1')
    for key, name in common.DIRECTORIES.items():
        dest = ROOT / name
        dest.mkdir(mode=0o700, exist_ok=True)
        require(common.private_dir(dest), 'wrong_private_cache')
        env[key] = str(dest)
    common.write_new(ROOT / 'launcher-started', (RUN_ID + '\n').encode())
    fd = os.open(ROOT / 'log/private-native.log', os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    os.dup2(fd, 1); os.dup2(fd, 2); os.close(fd)
    script = '''set -eo pipefail
source "$1/set_env.sh"
unset LD_PRELOAD ASCEND_VISIBLE_DEVICES ASCEND_CUSTOM_OPP_PATH
export ASCEND_RT_VISIBLE_DEVICES=0 PATH="${2%/*}:$PATH"
export PYTHONPATH="$3/site:$1/python/site-packages:$3/compiler${PYTHONPATH:+:$PYTHONPATH}"
exec "$2" -s -B "$4" --worker ${5:+--repeat-m1024}
'''
    os.execve('/bin/bash', ['/bin/bash', '--noprofile', '--norc', '-c', script, 'c32',
              str(sdk), str(common.VENV / 'bin/python'), str(common.RUNTIME), str(ROOT / SOURCES[0]),
              'yes' if repeat else ''], env)


def fixed_inputs(c02, old):
    """No host GEMM. Recreate C02's three input stations; read only real block 0."""
    s, rq, i = old['stations']['stations'], c02.reference, c02.c01_inputs
    floats = c02.frozen_rows()
    q8, rows = c02.quantise(floats)
    x, row_bytes = c02.model_bytes(q8), c02.model.scale_bytes(rows)
    require((sha(c02.model.float_bytes(floats)), sha(x), sha(row_bytes)) ==
            (s['float_input'], s['activation_i8'], s['activation_row_scale']), 'c02_input_stations')
    with rq.checked_file(i.WEIGHTS_PATH, i._check_file) as (fd, st):
        header, off, hsh = rq.read_header(fd, st.st_size, expected_length=i.HEADER_SIZE, expected_sha=i.HEADER_SHA)
        (wn, wm), (sn, sm) = rq.locate_qkv(rq.tensor_table(header, off, st.st_size), block=0)
        require((wn, sn) == (i.WEIGHT_NAME, i.SCALE_NAME), 'wrong_block0_tensors')
        i._check_tensor(wm, 'I8', (N, K), N*K); i._check_tensor(sm, 'F32', (N, 1), N*4)
        dense, weight_scales = rq.read_range(fd, wm), rq.read_range(fd, sm)
    require((hsh, sha(dense), sha(weight_scales)) == (old['header_sha256'], old['weight_sha256'],
            old['weight_scale_sha256']), 'real_weight_pins')
    px, pw = c02.slab_run.slab.pack_activation_i8(x), c02.unpack_weight(memoryview(dense))
    require((sha(px), sha(pw)) == (old['packed_activation_sha256'], old['packed_weight_sha256']),
            'packed_gm_input_pins')
    return (px, pw, bytearray([17])*32, bytearray([237])*32), row_bytes, weight_scales


def resident_slab(torch, npu, lib, c02, report):
    old_raw = c02.common.read_generated(c02.ROOT / 'receipt.json', 16384, root=c02.ROOT)
    require(sha(old_raw) == C02_RECEIPT, 'c02_receipt_pin')
    receipt = json.loads(old_raw); old = receipt['trials'][0]; stations = old['stations']['stations']
    require(receipt['completed'] and receipt['exact_accumulator_match'] and
            old['stations']['shape'] == {'m':M, 'k':K, 'n':N} and old['out_dtype'] == 'bf16', 'wrong_c02_case')
    report.update(c02_receipt_sha256=C02_RECEIPT, c02_stations=stations, weight_pins=old['stations']['pins'])
    # Deliberately keep the SAME allocation B05 writes. The Python transport in
    # measure_registered discards it; do not substitute that helper's CPU oracle.
    b, common = c02.slab_run, c02.common
    proof = report['b05'] = {}
    with c02.c01.existing_kernel(proof) as (path, symbol):
        raw, rbytes, wbytes = fixed_inputs(c02, old)
        ops = tuple(torch.frombuffer(buf, dtype=torch.int8).reshape(shape).to('npu:0')
                    for buf, shape in zip(raw, b.SHAPES[:4], strict=True))
        out = torch.full(b.SHAPES[-1], 1 << 29, device='npu:0', dtype=torch.int32)
        rows, cols = [torch.frombuffer(bytearray(buf), dtype=torch.float32).to('npu:0') for buf in (rbytes, wbytes)]
        tensors = (*ops, out)
        proof['operands'] = common.exact_gm_operands(torch, npu, tensors, b.SHAPES)
        require(all(sha(b.host_bytes(torch, t)) == sha(buf) for t, buf in zip(ops, raw)), 'gm_readback_changed')
        require(b.host_bytes(torch, rows) == rbytes and b.host_bytes(torch, cols) == wbytes, 'scale_staging_changed')
        handle = b.register_verified(lib, path, symbol, proof)
        stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
        torch.npu.synchronize()
        require(bool(stream.value) and torch.npu.current_device() == 0, 'stream_or_device')
        proof['launch_rc'] = lib.fa910a_launch(handle, symbol.encode('ascii'), 24, *(t.data_ptr() for t in tensors), stream)
        require(proof['launch_rc'] == 0, 'b05_launch_failed')
        proof['sync_rc'] = lib.fa910a_sync(stream)
        require(proof['sync_rc'] == 0, 'b05_sync_failed')
    import numpy as np
    blocked = b.host_bytes(torch, out)
    logical = c02.reference._unblocked_bytes(blocked)
    proof['accumulator_i32_dense_sha256'] = sha(logical)
    proof['accumulator_i32_packed_sha256'] = sha(blocked)
    require(proof['accumulator_i32_dense_sha256'] == stations['accumulator_i32'], 'c02_i32_mismatch')
    _, golden = c02.epilogue(np.frombuffer(logical, '<i4').reshape(M,N), np.frombuffer(rbytes,'<f4').tolist(),
                             np.frombuffer(wbytes,'<f4').tolist())
    require(sha(golden) == stations['output'] and len(golden) == M*N*2, 'c02_scalar_epilogue_mismatch')
    return out, rows, cols, golden


def word_store(torch, work):
    # Finite IEEE binary32 -> BF16 words, little endian. No signed right-shift
    # kernel or out-of-range int32->int16 cast is required on 910A. work belongs
    # exclusively to the epilogue (fresh FP32 tensor, disposable after store).
    bits = work.view(torch.int32)
    odd = bits.bitwise_and(0x10000).ne(0).to(torch.int32)
    bits.add_(0x7fff).add_(odd)
    return bits.view(torch.int16).reshape(*bits.shape, 2)[..., 1].contiguous()


def raw_words(torch, t):
    require(t.device == torch.device('npu:0') and t.is_contiguous() and t.dtype == torch.int16, 'not_device_words')
    return t.detach().cpu().numpy().astype('<i2', copy=False).tobytes()


def test_store(torch):
    # Independent quotient/remainder oracle: every finite BF16 high word,
    # below/at/above its midpoint, exponent carries, small subnormals and ±0.
    import numpy as np
    hi = np.arange(65536, dtype=np.uint32)
    hi = hi[(hi & 0x7f80) != 0x7f80][:, None]
    lo = np.array([0, 0x7fff, 0x8000, 0x8001, 0xffff], dtype=np.uint32)
    bits = (hi << 16) | lo
    expected = (hi + ((lo > 0x8000) | ((lo == 0x8000) & (hi % 2 == 1)))).astype('<u2').tobytes()
    x = torch.from_numpy(bits.view('<i4')).to('npu:0').view(torch.float32)
    actual = raw_words(torch, word_store(torch, x))
    require(actual == expected, 'independent_bf16_rne_word_store_mismatch')
    return dict(words=bits.size, exact=True, sha256=sha(actual))


def profile_residency(torch, functions, m):
    """Untimed hardware copy audit; timings never include profiler setup/export."""
    from torch_npu import profiler as p
    root = ROOT / ('profile-m%d' % m)
    root.mkdir(mode=0o700)
    cfg = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1, export_type=p.ExportType.Text)
    with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU], experimental_config=cfg,
                   on_trace_ready=p.tensorboard_trace_handler(str(root), worker_name='c32', async_mode=False)):
        for fn in functions:
            y = fn(); torch.npu.synchronize(); del y
    files = list(root.glob('**/trace_view.json'))
    require(len(files) == 1 and 0 < files[0].stat().st_size <= 64 << 20, 'missing_or_unbounded_residency_trace')
    events = json.loads(files[0].read_bytes())
    if isinstance(events, dict):
        events = events['traceEvents']
    pids = {e['pid'] for e in events if e['name'] == 'process_name' and e['args']['name'] == 'Ascend Hardware'}
    hw = [e for e in events if e.get('ph') == 'X' and e.get('pid') in pids]
    require(any('CORE' in e.get('args', {}).get('Task Type', '') for e in hw), 'no_observable_device_compute')
    # A CPU-fallback that consumes resident tensor values requires D2H. Allow
    # on-device copies and H2D scalar launch arguments, not unknown directions.
    transfers = []
    for e in hw:
        text = json.dumps([e['name'], e.get('args', {})]).lower().replace('_','').replace(' ','').replace('-','')
        require(not any(s in text for s in ('d2h','dtoh','devicetohost','h2h','hosttohost','aicpu')),
                'host_readback_or_cpu_task_in_epilogue')
        if 'memcpy' in text or 'memcopy' in text:
            require(any(s in text for s in ('d2d','dtod','devicetodevice','h2d','htod','hosttodevice')),
                    'unknown_memcpy_in_epilogue')
            transfers.append(e['name'])
    return dict(device_tasks=len(hw), verified_memcpy_tasks=len(transfers), trace_sha256=sha(files[0].read_bytes()))


def measure(torch, ep, operands, report, m, golden):
    import numpy as np
    first, candidate = (lambda f=f: f(*operands, out_dtype='bf16') for f in (ep.dense_first_epilogue, ep.packed_epilogue))
    case = dict(m=m, n=N, source='B05 M16' if m == 16 else 'same M16 rows repeated on device', phases={})
    report['cases'].append(case)
    def audit(y):
        require(tuple(y.shape) == (m,N), 'output_shape')
        raw = raw_words(torch, y)
        require(len(raw) == m*N*2, 'output_size')
        expected = np.frombuffer(golden, '<u2')
        case['last_bf16_word_mismatches'] = sum(int(np.count_nonzero(row != expected)) for row in
                np.frombuffer(raw,'<u2').reshape(m//M, M*N))
        case['last_output_sha256'] = sha(raw)
        require(case['last_bf16_word_mismatches'] == 0, 'bf16_word_mismatch')
        return case['last_output_sha256']
    # Golden before ANY timing; in particular do not measure a wrong store.
    for op in (first, candidate):
        y = op(); audit(y); del y
    case['residency_audit'] = profile_residency(torch, (first, candidate), m)
    for name, op in [('baseline',first), ('candidate',candidate), ('restored',first)]:
        samples = []; npu = torch.npu
        # One fresh warmup per phase. No live output retained across samples.
        y = op(); npu.synchronize(); del y
        npu.reset_peak_memory_stats(0)
        phase = case['phases'][name] = dict(allocated_before=npu.memory_allocated(0), reserved_before=npu.memory_reserved(0))
        for _ in range(REPS):
            npu.synchronize(); start = time.perf_counter_ns()
            y = op(); npu.synchronize()
            elapsed = time.perf_counter_ns() - start
            # Keep copies/hashes strictly OUTSIDE *every* timing interval.
            phase['output_sha256'] = audit(y); del y
            samples.append(elapsed / 1e6)
        phase.update(sync_wall_median_ms=statistics.median(samples), sync_wall_samples_ms=samples,
                     peak_allocated=npu.max_memory_allocated(0), peak_reserved=npu.max_memory_reserved(0),
                     compared_bf16_words_per_output=m*N, bf16_word_mismatches=0)


def run(torch, npu, plat, lib, c02, report, repeat):
    import packed_epilogue as ep
    require(Path(ep.__file__).resolve() == ROOT / 'packed_epilogue.py', 'wrong_epilogue_source')
    report['capacity'] = c02.slab_run.capacity(plat, lib)
    report['phase'] = 'b05_resident_accumulator'
    out, rows, weights, golden = resident_slab(torch, npu, lib, c02, report)
    original = ep._scaled
    def scaled(acc, x, w, bias, dtype):
        require(dtype == torch.bfloat16 and bias is None, 'unexpected_dtype_or_bias')
        # Same FP32 arithmetic from the staged helper, replacing only its final
        # BF16 cast, before (not after) the candidate's narrowing/gather boundary.
        return word_store(torch, original(acc, x, w, bias, torch.float32))
    report['phase'] = 'independent_word_store_gate'
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='(?i).*(fall.?back|fall back|not.*supported).*CPU.*')
        report['store_test'] = test_store(torch)
        ep._scaled = scaled
        try:
            report['phase'] = 'M16_golden_and_aba'
            measure(torch, ep, (out, rows, weights), report, M, golden)
            if repeat:
                report['phase'] = 'M1024_repeated_rows_aba'
                # [N/16,1024,16] repeats along M within each N1, not 64
                # independent full-input pipeline launches or a 1024-row GEMM.
                measure(torch, ep, (out.repeat(1,64,1), rows.repeat(64), weights), report, 1024, golden)
        finally:
            ep._scaled = original
            report['helper_restored'] = ep._scaled is original


def worker(repeat):
    import run_i8_micro as common
    common.check_private_runtime_root(ROOT, __file__)
    require(common.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN_ID+'\n').encode(), 'wrong_intent')
    signal.signal(signal.SIGTERM, common.stop_on_term)
    report = dict(schema='h3.convrot.packed_qkv_bench/v1', scope=SCOPE, run_id=RUN_ID, completed=False,
                  precision_accepted=False, model_forwards=0, collectives=0, cases=[], phase='admission',
                  activation='diagnostic synthetic C02 CK-quantized rows; real block-0 weights/weight scales',
                  store='finite FP32 RNE to INT16 BF16 storage words; not native BF16 arithmetic',
                  timing_scope='unprofiled warm resident epilogue only, host submission + NPU synchronization; bytes not transferred for validation inside timing')
    boot = common.BOOT.read_text().strip(); now = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    pins = {n: sha(common.read_small(ROOT/n, common.SOURCE_LIMIT, private=True)) for n in SOURCES}
    gate = json.loads(common.read_small(ROOT/'execution-gate.json', 8192, private=True))
    adm = common.checked_handoff(gate, boot_id=boot, now_ns=now, source_hashes=pins, scope=SCOPE, run_id=RUN_ID, sources=SOURCES)
    require(gate['start_comment'] == START and adm['handoff_age_ns'] < 30 * common.NS, 'wrong_or_expired_handoff')
    record(common, 'attempt.json', dict(run_id=RUN_ID, sources=pins, pid=os.getpid(), repeat_m1024=repeat, **adm))
    try:
        import run_ckquant as c02
        require(all(Path(sys.modules[n[:-3]].__file__).resolve() == ROOT/n for n in SOURCES[2:]), 'source_shadowed')
        require(sha(common.read_small(common.BRIDGE, 4 << 20)) == gate['bridge_sha256'] == common.BRIDGE_SHA and
                sha(common.read_small((common.SDK/'set_env.sh').resolve(), common.SOURCE_LIMIT)) == gate['cann_env_sha256'] == CANN,
                'sdk_or_bridge_not_pinned')
        common.with_checked_runtime(report, common.SDK.resolve(strict=True), lambda t,n,p,_tik,_llvm,lib: run(t,n,p,lib,c02,report,repeat))
        report.update(completed=True, phase='exact_epilogue_benchmark_only')
    except Exception as exc:
        common.write_new(ROOT/'private-error.txt', (type(exc).__name__+': '+str(exc)).encode(errors='replace')[:8192])
        report.update(error_type=type(exc).__name__, error_code=str(exc) if isinstance(exc, Refusal) else common.native_failure_code(exc))
    record(common, 'receipt.json', report)
    return 0 if report['completed'] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--one-attempt', action='store_true'); modes.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--repeat-m1024', action='store_true')
    a = ap.parse_args()
    return worker(a.repeat_m1024) if a.worker else bootstrap(a.repeat_m1024)


if __name__ == '__main__':
    sys.exit(main())
