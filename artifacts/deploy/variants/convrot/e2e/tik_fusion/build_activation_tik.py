#!/usr/bin/env python3
"""Build the fused CK activation TIK kernels on the ts-58 host.

This script only compiles; it never initialises an NPU and never launches a
kernel.  It follows the same private-root recipe as
``../fa_next/build_fa_next.py`` and the C41 epilogue bench:

  import tbe.common.platform as plat; plat.set_current_compile_soc_info('Ascend910A')
  from tbe import tik
  t, name, ins, outs = emit_kernel(tik, plat, m, k)
  t.BuildCCE(kernel_name=name, inputs=..., outputs=..., config=...)

Outputs go under ``<out>/cache/<kernel_name>/`` as ``.o``, ``.json`` and (best
effort) a disassembly text file.  A ``build_report.json`` records object and
metadata hashes plus the verified ABI metadata.

Usage (on ts-58, after sourcing the pinned CANN environment):
  python -B build_activation_tik.py --out /home/<private>/tik_fusion_out
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import activation_tik as act  # noqa: E402

DEFAULT_SDK = '/usr/local/Ascend/cann-9.2.0'
# The probe times the three logical M shapes.  The 12992 sequence is thirteen
# 1024-row blocks: the 704-row tail is zero-padded to 1024, exactly like
# block_projections.ResidentProjection, so only these two tile heights are
# needed.  The live 704-row tail is checked against an unpadded baseline run.
REQUIRED_TILE_M = (64, 1024)


def required_shapes():
    return [(m, k) for k in act.K_VALUES for m in REQUIRED_TILE_M]


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def kernel_name(m, k):
    return act.kernel_name(m, k)


def cache_dir(out_dir, m, k):
    return Path(out_dir) / 'cache' / kernel_name(m, k)


def check_metadata(obj, meta, name, blocks):
    """Fail-closed identity/ABI check (same schema as run_i8_micro)."""
    if type(meta) is not dict:
        raise ValueError('invalid kernel metadata')
    expected = (name, '.o', name + '__kernel0', 'AiCore', blocks,
                'RT_DEV_BINARY_MAGIC_ELF', 0, sha_bytes(obj))
    keys = ('binFileName', 'binFileSuffix', 'kernelName', 'coreType',
            'blockDim', 'magic', 'opParaSize', 'sha256')
    got = tuple(meta.get(k) for k in keys)
    if got != expected:
        raise ValueError('metadata/object identity mismatch: %r != %r' % (got, expected))
    if not isinstance(meta.get('parameters'), list) or len(meta['parameters']) != 5:
        raise ValueError('expected 5 GM parameters, got %r' % (meta.get('parameters'),))
    ws = meta.get('workspace')
    if ws is not None and (type(ws) is not dict or ws.get('num') != 0 or ws.get('size')):
        raise ValueError('unexpected workspace metadata: %r' % (ws,))
    return expected[2]


def find_objdump(sdk):
    sdk = Path(sdk)
    bases = [sdk / s for s in ('bin', 'compiler/ccec_compiler/bin',
                               'aarch64-linux/ccec_compiler/bin', 'aarch64-linux/bin',
                               'tools/ccec_compiler/bin', 'aarch64-linux/llvm/bin',
                               'tools/bisheng_compiler/bin',
                               'aarch64-linux/tools/bisheng_compiler/bin')]
    for which in ('ccec', 'llvm-objdump'):
        p = shutil.which(which)
        if p:
            bases.insert(0, Path(p).resolve().parent)
    for base in bases:
        p = (base / 'llvm-objdump').resolve()
        try:
            if p.is_file() and os.access(p, os.X_OK):
                return p
        except OSError:
            pass
    return None


def optional_disasm(obj_path, dest, sdk):
    """Best-effort disassembly + opcode histogram; never fails the build."""
    info = {'available': False}
    exe = find_objdump(sdk)
    if exe is None:
        info['error'] = 'llvm-objdump not found'
        return info
    try:
        proc = subprocess.run([str(exe), '-f', '-d', '-t', str(obj_path)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=60, check=False)
        if proc.returncode != 0 or not proc.stdout:
            info['error'] = 'rc=%d stderr=%s' % (proc.returncode,
                                                 proc.stderr.decode('utf-8', 'replace')[:200])
            return info
        text = proc.stdout.decode('utf-8', 'replace')
        path = Path(dest) / 'disasm.txt'
        path.write_text(text)
        hist = {}
        for line in text.splitlines():
            m = re.match(r'\s*[0-9a-fA-F]+:\s+[0-9a-fA-F]{8}\s+([A-Za-z][A-Za-z0-9_.]*)', line)
            if m:
                op = m.group(1)
                hist[op] = hist.get(op, 0) + 1
        ordered = sorted(hist.items(), key=lambda kv: (-kv[1], kv[0]))
        info.update(
            available=True, path=str(path), sha256=sha_file(path),
            instruction_lines=sum(hist.values()),
            mnemonic_histogram=dict(ordered[:40]),
            other_mnemonics=sum(c for _, c in ordered[40:]),
            has_vdiv=any('DIV' in op.upper() for op in hist),
            has_recip=any('RECIP' in op.upper() or 'VREC' in op.upper() for op in hist),
            has_vconv=any('CONV' in op.upper() for op in hist),
            has_vnchwconv=any('NCHW' in op.upper() or 'TRANS' in op.upper() for op in hist),
            div_lines=[ln.strip() for ln in text.splitlines()
                       if 'DIV' in ln.upper() and re.match(r'\s*[0-9a-fA-F]+:', ln)][:12],
        )
    except Exception as exc:  # noqa: BLE001 - best effort only
        info['error'] = '%s: %s' % (type(exc).__name__, str(exc)[:200])
    return info


def verify_cached(out_dir, m, k):
    """Return a valid record for an existing build, or None."""
    name = kernel_name(m, k)
    blocks = min(24, m // 8)
    d = cache_dir(out_dir, m, k)
    obj_p, meta_p = d / (name + '.o'), d / (name + '.json')
    if not (obj_p.is_file() and meta_p.is_file()):
        return None
    try:
        obj = obj_p.read_bytes()
        meta = json.loads(meta_p.read_text())
        check_metadata(obj, meta, name, blocks)
    except Exception:  # noqa: BLE001
        return None
    info = _read_sidecar(d)
    return _record(m, k, name, blocks, d, obj_p, meta_p, obj, meta_p.read_bytes(),
                   reused=True, build_s=0.0, disasm=None,
                   pack_mode=info.get('pack_mode'),
                   pack_preferred=info.get('preferred_pack_mode'),
                   pack_failed_attempts=info.get('failed_attempts', []))


def _read_sidecar(d):
    p = Path(d) / 'pack_info.json'
    if not p.is_file():
        return {}
    try:
        info = json.loads(p.read_text())
        return info if isinstance(info, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _record(m, k, name, blocks, d, obj_p, meta_p, obj, meta_raw, reused, build_s, disasm,
            pack_mode=None, pack_preferred=None, pack_failed_attempts=()):
    cg = act.chunk_groups_for(k)
    return {
        'm': m, 'k': k, 'name': name, 'symbol': name + '__kernel0',
        'block_dim': blocks, 'chunk_groups': cg, 'chunk': cg * act.GROUP,
        'explicit_ub_bytes': act.explicit_ub_bytes(k),
        'object': str(obj_p), 'metadata': str(meta_p),
        'object_sha256': sha_bytes(obj), 'metadata_sha256': sha_bytes(meta_raw),
        'reused': reused, 'build_s': round(build_s, 3), 'disasm': disasm,
        'pack_mode': pack_mode,
        'pack_preferred': pack_preferred,
        'pack_failed_attempts': list(pack_failed_attempts),
    }


class _AttemptCapture:
    """Capture the Python prints and fds 1/2 of one build attempt.

    TIK reports instruction-validation errors by printing the error text to
    stdout and raising SystemExit (not Exception).  Capturing both the Python
    streams and the file descriptors keeps that text for the receipt's
    failed_attempts entry, and lets the build driver continue to the scalar
    fallback instead of aborting the whole probe.
    """

    def __init__(self):
        self.py = io.StringIO()
        self.fd_text = ''
        self._tmp = None
        self._saved = []
        self._old = None

    def __enter__(self):
        self._old = (sys.stdout, sys.stderr)
        try:
            self._saved = [os.dup(1), os.dup(2)]
            self._tmp = tempfile.TemporaryFile()
            os.dup2(self._tmp.fileno(), 1)
            os.dup2(self._tmp.fileno(), 2)
        except OSError:
            self._saved = []
            self._tmp = None
        sys.stdout = self.py
        sys.stderr = self.py
        return self

    def __exit__(self, *exc_info):
        if self._old is not None:
            sys.stdout, sys.stderr = self._old
            self._old = None
        for fd, saved in zip((1, 2), self._saved):
            try:
                os.dup2(saved, fd)
            finally:
                os.close(saved)
        self._saved = []
        if self._tmp is not None:
            try:
                self._tmp.seek(0)
                self.fd_text = self._tmp.read().decode('utf-8', 'replace')
            finally:
                self._tmp.close()
                self._tmp = None
        return False

    def text(self):
        return '\n'.join(p for p in (self.py.getvalue(), self.fd_text) if p)


def ensure_built(out_dir, m, k, *, force=False, disasm=True,
                 sdk=DEFAULT_SDK, quiet=False, allow_build=True):
    """Build (or reuse) one kernel and return its verified record."""
    out_dir = Path(out_dir)
    name = kernel_name(m, k)
    blocks = min(24, m // 8)
    dest = cache_dir(out_dir, m, k)
    if not force:
        rec = verify_cached(out_dir, m, k)
        if rec is not None:
            if disasm and rec.get('disasm') is None:
                rec['disasm'] = optional_disasm(rec['object'], dest, sdk)
            return rec
    if not allow_build:
        raise RuntimeError('cached kernel missing and --skip-build was requested: %s' % name)

    import tbe.common.platform as plat
    from tbe import tik
    plat.set_current_compile_soc_info('Ascend910A')
    if (plat.get_soc_spec('FULL_SOC_VERSION') != 'Ascend910A'
            or plat.get_soc_spec('Compiler_arch') != 'dav-c100'):
        raise RuntimeError('compile target is not Ascend910A/dav-c100')

    preferred = act.pack_mode_for(plat)
    # Always try the vector pack first: the platform query can be more
    # conservative than the compiler.  A compiler rejection is recorded and
    # retried with the scalar emitter.
    attempts = [act.PACK_VEC, act.PACK_SCALAR]
    failed_attempts = []
    chosen = None
    t0 = time.monotonic()
    for attempt, mode in enumerate(attempts):
        work = out_dir / 'build' / (name if attempt == 0 else name + '_' + mode)
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(mode=0o700, parents=True)
        cwd = os.getcwd()
        capture = _AttemptCapture()
        failure = None
        try:
            os.chdir(work)
            try:
                with capture:
                    instance, emitted, inputs, outputs = act.emit_kernel(
                        tik, plat, m, k, pack_mode=mode)
                    if emitted != name:
                        raise RuntimeError('emitter name mismatch: %s' % emitted)
                    instance.BuildCCE(
                        kernel_name=emitted, inputs=list(inputs), outputs=list(outputs),
                        config={'save_temp_cce_file': True, 'dump_cce_code': False})
            except BaseException as exc:  # TIK validation raises SystemExit too
                if isinstance(exc, KeyboardInterrupt):
                    raise
                failure = exc
            if failure is not None:
                captured = capture.text()
                failed_attempts.append({
                    'pack_mode': mode,
                    'error': '%s: %s' % (type(failure).__name__,
                                         str(failure)[:1000]),
                    'output_tail': captured[-2000:] if captured else ''})
                if captured and not quiet:
                    print('--- failed %s %s attempt output ---' % (name, mode),
                          file=sys.stderr)
                    print(captured[-4000:], file=sys.stderr)
                if attempt == len(attempts) - 1:
                    raise RuntimeError(
                        'all pack attempts failed for %s: %s' % (name, failed_attempts)
                    ) from failure
                continue
        finally:
            os.chdir(cwd)
        src_o = work / 'kernel_meta' / (name + '.o')
        src_j = work / 'kernel_meta' / (name + '.json')
        if not src_o.is_file() or not src_j.is_file():
            failed_attempts.append({
                'pack_mode': mode,
                'error': 'TIK build produced no object/metadata: %s' % src_o})
            if attempt == len(attempts) - 1:
                raise RuntimeError('TIK build produced no object/metadata: %s' % src_o)
            continue
        chosen = (mode, src_o, src_j)
        break
    if chosen is None:
        raise RuntimeError('no kernel build attempt succeeded')
    elapsed = time.monotonic() - t0
    mode, src_o, src_j = chosen
    obj = src_o.read_bytes()
    meta_raw = src_j.read_bytes()
    meta = json.loads(meta_raw)
    check_metadata(obj, meta, name, blocks)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    obj_p, meta_p = dest / (name + '.o'), dest / (name + '.json')
    shutil.copy2(src_o, obj_p)
    shutil.copy2(src_j, meta_p)
    (dest / 'pack_info.json').write_text(
        json.dumps({'pack_mode': mode, 'preferred_pack_mode': preferred,
                    'failed_attempts': failed_attempts},
                   indent=2, sort_keys=True) + '\n')
    d = optional_disasm(obj_p, dest, sdk) if disasm else None
    rec = _record(m, k, name, blocks, dest, obj_p, meta_p, obj, meta_raw,
                  reused=False, build_s=elapsed, disasm=d,
                  pack_mode=mode, pack_preferred=preferred,
                  pack_failed_attempts=failed_attempts)
    if not quiet:
        print('BUILT %s in %.2fs uv=%d pack=%s disasm=%s%s' % (
            name, elapsed, rec['explicit_ub_bytes'], mode,
            bool(d and d.get('available')),
            (' failed=' + json.dumps(failed_attempts)) if failed_attempts else ''),
            file=sys.stderr)
    return rec


def build_all(out_dir, shapes=None, *, force=False, disasm=True,
              sdk=DEFAULT_SDK, write_report=True, quiet=False, allow_build=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    shapes = list(shapes) if shapes is not None else required_shapes()
    records = []
    for m, k in shapes:
        records.append(ensure_built(out_dir, m, k, force=force, disasm=disasm,
                                    sdk=sdk, quiet=quiet, allow_build=allow_build))
    report = {
        'schema': 'h3.act_tik.build/v1',
        'sdk': str(sdk),
        'compiled': not all(r['reused'] for r in records),
        'kernels': {r['name']: r for r in records},
    }
    if write_report:
        (out_dir / 'build_report.json').write_text(
            json.dumps(report, indent=2, sort_keys=True) + '\n')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='tik_fusion_out',
                    help='private output directory (default ./tik_fusion_out)')
    ap.add_argument('--m', type=int, action='append', default=None,
                    help='tile height M (repeatable); default all required tiles')
    ap.add_argument('--k', type=int, action='append', default=None,
                    help='reduction width K (repeatable); default all required K')
    ap.add_argument('--rebuild', action='store_true', help='ignore cached objects')
    ap.add_argument('--no-disasm', action='store_true')
    ap.add_argument('--no-report', action='store_true')
    ap.add_argument('--sdk', default=os.environ.get('SDK', DEFAULT_SDK))
    a = ap.parse_args()
    ms = a.m if a.m else list(REQUIRED_TILE_M)
    ks = a.k if a.k else list(act.K_VALUES)
    shapes = [(m, k) for k in ks for m in ms]
    report = build_all(a.out, shapes, force=a.rebuild, disasm=not a.no_disasm,
                       sdk=a.sdk, write_report=not a.no_report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
