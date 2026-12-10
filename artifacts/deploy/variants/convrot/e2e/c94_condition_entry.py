"""C94: one new, guarded entry to the *unchanged* C91 execute_joined.

C91's previous CLI failed while evaluating its completion/attempt JSON helper.
Use only stdlib at entry, write an exclusive attempt after validating the C94
root/launcher intent, then import the authorization and model/runtime helpers
inside the receipt-producing try. Never execute C91's defective main or derive
permission from a stale C91 marker. This is not a new numerical implementation.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import warnings

RUN = 'e2e20261210c94'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
ENGINE = 'e9d8fcdd58c7bf14fe250e6f3f4b6e26d1ccb386b0c868bca620e658555f6565'
GOMP = '611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43'


def packed(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic', action='store_true', required=True)
    parser.parse_args()
    # Read-only safety checks first. A bad marker, consumed target or wrong host
    # must not cause any attempted write, including writing an error receipt.
    import run_i8_micro as common
    common.check_private_runtime_root(ROOT, __file__)
    require(common.read_small(ROOT/'launcher-started', 64, private=True) == (RUN+'\n').encode(), 'incorrect C94 launcher marker')
    common.write_new(ROOT/'attempt.json', packed({'run_id': RUN, 'pid': os.getpid()}))
    start = time.perf_counter()
    report = dict(run_id=RUN, phase='attempt_recorded', completed=False, runtime={},
                  engine_source_sha256=ENGINE, production_admitted=False, cuda_compared=False, full_clip=False)

    def save(name, data):
        require(type(name) is str and name and Path(name).name == name and name not in ('.','..'), 'invalid receipt name')
        raw = packed(data)
        require(len(raw) <= 131072, 'oversize receipt')
        common.write_new(ROOT/(name+'.json'), raw)

    try:
        signal.signal(signal.SIGTERM, common.stop_on_term)
        report['phase'] = 'verify_c94_lease'
        from round43_guard import verified
        auth = verified(ROOT,'c94')
        require(auth() is True, 'expired C94 lease')
        report['phase'] = 'confirm_c91_startup_failure'
        original = Path('/home/h3-convrot-i8-e2e20261210c91')
        require(common.private_dir(original) and not any(os.path.lexists(original/name) for name in ('receipt.json','attempt.json')), 'unexpected C91 original markers')
        log = common.read_generated(original/'log/native.log',16384,root=original)
        execution_gate = common.read_small(original/'execution-gate.json',16384,private=True)
        require(len(log)==948 and hashlib.sha256(log).hexdigest()=='4d673678ccb10342bfcb9bedb3093514d3acc7defaa2cf65b17417bb551fc92c' and
                b"NameError: name 'gate' is not defined" in log and hashlib.sha256(execution_gate).hexdigest()=='bd2a83a7e992956520d7066b731f6b74d1fca662a1b989c2438d7f3ffa9c84be','changed C91 original entry failure')
        report.update(c91_native_log_sha256=hashlib.sha256(log).hexdigest(), c91_execution_gate_sha256=hashlib.sha256(execution_gate).hexdigest(), c91_numerical_path_previously_executed=False)
        report['phase'] = 'verify_c91_engine'
        require(hashlib.sha256(common.read_small(ROOT/'c91_stable_refiner.py', 1<<20, private=True)).hexdigest() == ENGINE,
                'wrong C91 implementation')
        report['phase'] = 'import_private_engine'
        import c91_stable_refiner as engine
        require(Path(engine.__file__).resolve() == ROOT/'c91_stable_refiner.py' and callable(engine.execute_joined), 'unverified C91 callable')
        report['phase'] = 'load_openmp'
        so = common.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
        require(common.digest(common.read_small(so,4<<20)) == GOMP, 'openmp digest mismatch')
        omp = ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        sys.path.insert(1,str(common.RUNTIME/'omni'))
        report['phase'] = 'checked_runtime'

        def check(t,*_):
            try:
                require(auth() is True, 'lease expired before device callback')
                report['phase'] = 'c91_execute_joined'
                t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
                engine.execute_joined(t, ROOT, auth, report, save)
                require(report.get('c91_verified') is True and report.get('joined_checks_passed') is True, 'missing joined C91 gates')
            except Exception as exc:
                # with_checked_runtime may replace a forward failure in finally.
                report.update(callback_error_type=type(exc).__name__, callback_error=str(exc)[:700])
                raise

        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
            common.with_checked_runtime(report['runtime'],common.SDK.resolve(strict=True),check)
        require(report['runtime'].get('process_math_modes_restored') is True and auth() is True,
                'missing math-mode restoration or expired lease')
        report.update(completed=True,phase='c94_verified',disposition='PASS_TWO_PASSES_SAMPLED_CONDITIONING_ONLY')
    except Exception as exc:
        report.update(error_type=report.get('callback_error_type',type(exc).__name__),
                      error=report.get('callback_error',str(exc)[:700]),
                      location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(exc.__traceback__)[-9:]],
                      disposition='REJECT_OR_INCOMPLETE')
        common.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    report['elapsed_s'] = time.perf_counter()-start
    save('receipt',report)
    return int(not report['completed'])


if __name__=='__main__':
    raise SystemExit(main())
