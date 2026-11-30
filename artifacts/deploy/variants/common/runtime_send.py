#!/usr/bin/env python3
"""Read only a named, already-working ARM runtime and stream it directly.

This sender must run on the explicitly authorized runtime source, never on
Mac, with an existing TLS listener on a leased receiver. The four input trees
are compile/runtime files only. No home directory, model, private environment,
cache or output directory is in the scan, and no file is written at source.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import ssl
import stat
import sys
import tarfile
import time

SITE = Path('/data/h3fast/rt/lib/python3.12/site-packages')
OMNI = Path('/data/h3fast/ref/vllm-omni')
KERNEL = Path('/data/h3fast/ref/fa_pkg_v1/flash_attention')
FA_LIB = Path('/data/h3fast/ref/libfa910a.so')
CANN_PY = Path('/usr/local/Ascend/cann-9.2.0/python/site-packages')
ALLOWED_COMPILER = {'scipy', 'scipy.libs', 'scipy-1.18.1.dist-info', 'decorator', 'decorator.py',
                    'decorator-5.3.2.dist-info', 'absl', 'absl_py-0.12.0.dist-info',
                    'te', 'te-0.4.0.dist-info', 'schedule_search', 'schedule_search-0.0.1.dist-info',
                    'tbe', 'auto_tune'}
RECEIVERS = ('100.86.239.30', '100.65.44.54')
LIMIT_BYTES = 32 * 1024**3
BANNED_SUFFIX = ('.pyc', '.pyo', '.lock', '.partial', '.safetensors', '.pth', '.gguf', '.pt', '.bin', '.ckpt')


def excluded(path):
    s = path.name
    # In these exact package roots, directories such as transformers/models
    # and vllm_omni/.../models contain Python implementations, not weights.
    return s.startswith('.') or s in {'__pycache__', 'credentials', 'hf_cache'} or s.endswith(BANNED_SUFFIX)


class HashingFile:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()
        self.count = 0

    def read(self, size):
        data = self.source.read(size)
        self.digest.update(data)
        self.count += len(data)
        return data


class PacedStream:
    def __init__(self, peer, mib_per_s):
        self.peer = peer
        self.rate = mib_per_s * (1 << 20)
        self.start = time.monotonic()
        self.total = 0

    def write(self, data):
        self.peer.sendall(data)
        self.total += len(data)
        delay = self.start + (self.total - (2 << 20)) / self.rate - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        return len(data)

    def flush(self):
        pass


def add_runtime(archive, source_pairs):
    manifest = {}
    total = 0

    def put(path, name):
        nonlocal total
        raw = path.lstat()
        item = tarfile.TarInfo(name)
        item.mode = 0o700 if raw.st_mode & 0o111 else 0o600
        if stat.S_ISLNK(raw.st_mode):
            target = os.readlink(path)
            if PurePosixPath(target).is_absolute():
                raise ValueError(f'absolute link is not relocatable: {name}')
            item.type, item.linkname = tarfile.SYMTYPE, target
            archive.addfile(item)
            manifest[name] = {'type': 'symlink', 'target': target}
        elif stat.S_ISDIR(raw.st_mode):
            item.type, item.mode = tarfile.DIRTYPE, 0o700
            archive.addfile(item)
            manifest[name] = {'type': 'directory'}
            for child in sorted(path.iterdir()):
                if not excluded(child):
                    put(child, name + '/' + child.name)
        elif stat.S_ISREG(raw.st_mode):
            if raw.st_size > 5 * 1024**3 or total + raw.st_size > LIMIT_BYTES:
                raise ValueError('runtime byte cap exceeded')
            item.size = raw.st_size
            with path.open('rb') as f:
                pin = os.fstat(f.fileno())
                if (pin.st_dev, pin.st_ino, pin.st_mtime_ns, pin.st_size) != (raw.st_dev, raw.st_ino, raw.st_mtime_ns, raw.st_size):
                    raise ValueError('source changed since lstat')
                d = HashingFile(f)
                archive.addfile(item, d)
                if (d.count != raw.st_size or os.fstat(f.fileno()).st_mtime_ns != raw.st_mtime_ns):
                    raise ValueError('runtime changed during read')
                manifest[name] = {'type': 'file', 'bytes': d.count, 'sha256': d.digest.hexdigest()}
                total += d.count
        else:
            raise ValueError(f'unsupported source entry: {name}')
        if len(manifest) > 160_000:
            raise ValueError('runtime file count exceeds cap')

    for root in ('site', 'omni', 'fa', 'compiler'):
        item = tarfile.TarInfo(root)
        item.type, item.mode = tarfile.DIRTYPE, 0o700
        archive.addfile(item)
        manifest[root] = {'type': 'directory'}
    for path, name in source_pairs:
        for parent in reversed(list(PurePosixPath(name).parents)):
            p = str(parent)
            if p != '.' and p not in manifest:
                item = tarfile.TarInfo(p)
                item.type, item.mode = tarfile.DIRTYPE, 0o700
                archive.addfile(item)
                manifest[p] = {'type': 'directory'}
        put(path, name)
    final = json.dumps({'schema': 'h3-runtime-bundle-v1', 'source_host': 'ascend87', 'files': manifest},
                       sort_keys=True).encode()
    item = tarfile.TarInfo('runtime-source-manifest.json')
    item.size, item.mode = len(final), 0o600
    archive.addfile(item, io.BytesIO(final))
    return total, len(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--peer', choices=RECEIVERS, required=True)
    parser.add_argument('--port', type=int, default=28429)
    parser.add_argument('--peer-cert-sha256', required=True, help='SHA-256 of DER certificate sent through control plane')
    parser.add_argument('--rate-mib', type=int, default=12, choices=range(1, 25))
    parser.add_argument('--models-source-only', action='store_true', help='copy only omitted package implementation subtrees')
    a = parser.parse_args()
    if socket.gethostname() != 'ascend87' or sys.platform != 'linux' or not 1024 <= a.port <= 65535:
        parser.error('not the named source or private port')
    if not re.fullmatch(r'[a-f0-9]{64}', a.peer_cert_sha256):
        parser.error('invalid certificate pin')
    token = sys.stdin.buffer.readline(66).strip()
    if not re.fullmatch(rb'[a-f0-9]{64}', token):
        parser.error('expected transient 32-byte token on stdin')
    entries = [(p, 'site/' + p.name) for p in sorted(SITE.iterdir()) if not excluded(p)]
    entries += [(OMNI / n, 'omni/' + n) for n in ('vllm_omni', 'vllm_omni.egg-info', 'pyproject.toml')]
    entries += [(KERNEL, 'fa/flash_attention'), (FA_LIB, 'fa/libfa910a.so')]
    entries += [(p, 'compiler/' + p.name) for p in sorted(CANN_PY.iterdir())
                if p.name in ALLOWED_COMPILER and not p.is_symlink()]
    if a.models_source_only:
        # Separate entries from implementation packages only; no deployment
        # checkpoint paths. Parents are made explicit in the archive.
        entries = [(p, 'site/' + str(p.relative_to(SITE))) for p in sorted(SITE.glob('**/models'))
                   if p.is_dir() and not p.is_symlink() and all(not x.startswith('.') and x != '__pycache__' for x in p.relative_to(SITE).parts)]
        pkg = OMNI / 'vllm_omni'
        entries += [(p, 'omni/vllm_omni/' + str(p.relative_to(pkg))) for p in sorted(pkg.glob('**/models'))
                    if p.is_dir() and not p.is_symlink() and all(not x.startswith('.') and x != '__pycache__' for x in p.relative_to(pkg).parts)]
        names = {name for _, name in entries}
        entries = [(p, name) for p, name in entries if not any(str(x) in names for x in PurePosixPath(name).parents)]
    # The source and target clocks differ by hours. Authenticate the exact
    # ephemeral DER fingerprint before *any* token or runtime bytes are sent
    # (this is pin-based verification, not an unauthenticated TLS channel).
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    with socket.create_connection((a.peer, a.port), timeout=14) as sock:
        sock.settimeout(120)
        with context.wrap_socket(sock, server_hostname=a.peer) as conn:
            actual = hashlib.sha256(conn.getpeercert(binary_form=True)).hexdigest()
            if not hmac.compare_digest(actual, a.peer_cert_sha256):
                raise ValueError('exact transient peer certificate pin failed')
            conn.sendall(token + b'\n')
            paced = PacedStream(conn, a.rate_mib)
            with gzip.GzipFile(fileobj=paced, mode='wb', compresslevel=1, mtime=0) as bundle:
                with tarfile.open(fileobj=bundle, mode='w|', format=tarfile.PAX_FORMAT) as tar:
                    total, count = add_runtime(tar, entries)
            # A control-plane observer cross-checks the receiver's independently
            # verified manifest. Do not wait for an in-band ack with gzip open.
            conn.shutdown(socket.SHUT_WR)
    print(json.dumps({'scope': 'explicit_runtime_only', 'source': socket.gethostname(), 'receiver': a.peer,
                      'entries': count, 'compressed_bytes': paced.total, 'uncompressed_bytes': total}), flush=True)


if __name__ == '__main__':
    main()
