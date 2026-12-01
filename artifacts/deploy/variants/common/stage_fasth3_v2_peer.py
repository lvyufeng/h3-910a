#!/usr/bin/env python3
"""R324 direct TLS/authenticated FastH3 V2 staging, not serving or conversion.

Source: exact ts-134 source tree. Select ONE approved receiver per control.
Only 16 pinned transformer artifacts and the two byte-exact published metadata
files are endpoints. Original Git-blob authority is retained inside the bounded
control manifest; its SHA transport identity is recomputed from those same
source bytes, and original identities are independently rechecked on receiver.
No model payload crosses the controller. No R323 success is assumed.
"""
from __future__ import annotations
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import ssl
import sys
import time

import peer_stage_server as server
from peer_stage_pull import pull, sha256_file

SOURCE = Path('/home/mseco/h3-variants-21-source-20261130')
TRANSFORMER = SOURCE / 'fasth3-v2-transformer'
RELEASE = SOURCE / 'fasth3-v2-release-meta'
SOURCE_HOST, SOURCE_IP, PORT = 'mseco-4090', '100.64.122.53', 28439
RECEIVERS = {'ascend58': ('100.65.44.54', Path('/home/h3-variants-324-fasth3-v2')),
             'ascend88': ('100.86.239.30', Path('/data2/h3-variants-324-fasth3-v2'))}
REPO = 'FastVideo/FastVideo-FastH3-8-Step-V2'
REVISION = '3da2ddfe1954d9cda4c05b643dc0f26007a655c5'
TREE_SHA = '42be0ee6f0ac7ce5cfacf8bf6291e149eadbb9e2a0387f0cce84bb8f881afb6c'
TREE_BYTES = 70099653385
META_RECEIPT_BYTES = 472
META_RECEIPT_SHA = '47253f0be5b5a6086b25e1f9b6bf0c3d4e8a1df07af6f1f6383a4485acea58f8'
META = {
    'fastvideo_inference.json': (977, '135da311f7abfb4fd4036dfe7466b3b72b963e12', '6e7d92661c607c30f36743579e84baddffe50b8306668d670307208a24f65335'),
    'modular_model_index.json': (3064, '7d45517bfd81aa1201521f5bfdcbc3bbf12fced1', '8b4dd4222fa63565537f2f0286d25e0de07c96c6a58980d9ffe7cf7d51422b7c'),
}
HEX = re.compile(r'[a-f0-9]{64}\Z')
SCOPE = 'direct_original_fasth3_v2_objects_no_conversion_no_inference'


def physical(path, *, directory=False):
    if not path.is_absolute() or path.resolve() != path or (not path.is_dir() if directory else not path.is_file()):
        raise ValueError('Expected canonical physical local path: ' + str(path))
    return path


def metadata(path):
    physical(path)
    if not 0 < path.stat().st_size < 1024**2: raise ValueError('Bounded metadata required')
    return path.read_bytes()


def parse(raw):
    return json.loads(raw, object_pairs_hook=server.unique_pairs)


def row_valid(row):
    if not isinstance(row, dict) or set(row) != {'bytes', 'algorithm', 'digest'}:
        raise ValueError('Wrong original source identity schema')
    n, algo, digest = row['bytes'], row['algorithm'], row['digest']
    if type(n) is not int or n <= 0 or algo not in ('sha256', 'git_blob_sha1') or not isinstance(digest, str) or not re.fullmatch(r'[a-f0-9]{64}' if algo == 'sha256' else r'[a-f0-9]{40}', digest):
        raise ValueError('Invalid original source object identity')


def source_authorities(tree_raw, release_raw):
    if not hmac.compare_digest(hashlib.sha256(tree_raw).hexdigest(), TREE_SHA):
        raise ValueError('Not the independently pinned actual 16-object V2 staged-tree')
    tree = parse(tree_raw)
    if set(tree) != {'repository', 'revision', 'total_bytes', 'objects'} or (tree['repository'], tree['revision'], tree['total_bytes']) != (REPO, REVISION, TREE_BYTES):
        raise ValueError('Wrong original V2 tree identity')
    objects = tree['objects']
    if not isinstance(objects, dict) or len(objects) != 16:
        raise ValueError('Exactly 16 original transformer files required')
    for name, row in objects.items():
        p = PurePosixPath(name)
        if str(p) != name or len(p.parts) != 2 or p.parts[0] != 'transformer' or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', p.name):
            raise ValueError('Endpoint outside the original transformer directory')
        row_valid(row)
        if (name.endswith('.safetensors') and row['bytes'] > 8 * 2**30) or (not name.endswith('.safetensors') and row['bytes'] >= 1024**2):
            raise ValueError('Source object outside bounded shard/control size')
    if sum(row['bytes'] for row in objects.values()) != TREE_BYTES or sum(n.endswith('.safetensors') for n in objects) != 14 or sum(n.endswith('.safetensors.index.json') for n in objects) != 1 or 'transformer/config.json' not in objects:
        raise ValueError('Wrong 14-shard/config/index byte census')
    if len(release_raw) != META_RECEIPT_BYTES or hashlib.sha256(release_raw).hexdigest() != META_RECEIPT_SHA:
        raise ValueError('Wrong independently pinned source release receipt bytes')
    release = parse(release_raw)
    expected_meta = {name: {'bytes': size, 'algorithm': 'git_blob_sha1', 'digest': git} for name, (size, git, _) in META.items()}
    if release != {'repository': REPO, 'revision': REVISION, 'total_bytes': sum(v[0] for v in META.values()), 'objects': expected_meta}:
        raise ValueError('Release receipt is not the two independently pinned public JSON files')
    return dict(objects, **expected_meta)


def file_identity(path, authority):
    """One read verifies original SHA/Git blob while deriving transport SHA."""
    physical(path); row_valid(authority)
    before = path.stat()
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    size, algo = authority['bytes'], authority['algorithm']
    if before.st_size != size: raise ValueError('Original source object size differs')
    sha = hashlib.sha256(); original = sha if algo == 'sha256' else hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            sha.update(block)
            if original is not sha: original.update(block)
    if identity(path.stat()) != identity(before) or original.hexdigest() != authority['digest']:
        raise ValueError('Actual bytes do not match original independent object identity')
    return sha.hexdigest()


def control_path(control, *, new=False):
    if not control.is_absolute() or control.resolve() != control or control.parent != SOURCE or not re.fullmatch(r'tls-fasth3-v2-324(?:-[a-z0-9-]+)?', control.name):
        raise ValueError('Use a designated fresh source-private R324 TLS control directory')
    if new and (control.exists() or control.is_symlink()): raise FileExistsError(control)
    if not new:
        physical(control, directory=True)
        if control.stat().st_uid != os.getuid() or control.stat().st_mode & 0o077: raise ValueError('Private source control required')


def build(control, receiver):
    if receiver not in RECEIVERS: raise ValueError('Only one explicitly approved receiver')
    control_path(control, new=True)
    tree_raw, release_raw = metadata(TRANSFORMER / 'staged-tree.json'), metadata(RELEASE / 'staged-tree.json')
    authorities = source_authorities(tree_raw, release_raw)
    rows, allow = {}, {}
    for i, name in enumerate(sorted(authorities)):
        path = (RELEASE if name in META else TRANSFORMER) / name
        digest = file_identity(path, authorities[name])
        if name in META and digest != META[name][2]: raise ValueError('Published metadata SHA differs')
        key = f'v{i:03d}'
        rows[key] = {'path': name, 'bytes': authorities[name]['bytes'], 'sha256': digest}
        allow[key] = {**rows[key], 'path': str(path)}
    envelope = {'schema': 1, 'scope': SCOPE, 'repository': REPO, 'revision': REVISION, 'receiver': receiver,
        'source_tree_base64': base64.b64encode(tree_raw).decode(), 'release_tree_base64': base64.b64encode(release_raw).decode(), 'objects': rows}
    check_manifest(envelope, receiver)
    control.mkdir(mode=0o700)
    for name, row in (('receiver.json', envelope), ('allow.json', allow)):
        with (control / name).open('x') as handle: json.dump(row, handle, sort_keys=True); handle.write('\n')
    return {'source': SOURCE_HOST, 'receiver': receiver, 'objects': 18, 'transformer_bytes': TREE_BYTES,
            'total_bytes': sum(row['bytes'] for row in rows.values()), 'manifest_sha256': sha256_file(control / 'receiver.json'),
            'source_actual_bytes_rehashed': True, 'service_enabled': False}


def check_manifest(envelope, receiver):
    if receiver not in RECEIVERS or not isinstance(envelope, dict) or set(envelope) != {'schema', 'scope', 'repository', 'revision', 'receiver', 'source_tree_base64', 'release_tree_base64', 'objects'} or (envelope['schema'], envelope['scope'], envelope['repository'], envelope['revision'], envelope['receiver']) != (1, SCOPE, REPO, REVISION, receiver):
        raise ValueError('Wrong exact chosen-peer V2 transport manifest')
    try:
        tree_raw = base64.b64decode(envelope['source_tree_base64'], validate=True)
        release_raw = base64.b64decode(envelope['release_tree_base64'], validate=True)
    except Exception as exc: raise ValueError('Original receipt bytes must be canonical base64') from exc
    authorities = source_authorities(tree_raw, release_raw)
    rows = envelope['objects']
    if not isinstance(rows, dict) or set(rows) != {f'v{i:03d}' for i in range(18)}: raise ValueError('Exactly 18 approved endpoints required')
    names = set()
    for row in rows.values():
        if not isinstance(row, dict) or set(row) != {'path', 'bytes', 'sha256'}: raise ValueError('Wrong transport row schema')
        name = row['path']
        if not isinstance(name, str) or name not in authorities or name in names or type(row['bytes']) is not int or row['bytes'] != authorities[name]['bytes'] or not isinstance(row['sha256'], str) or not HEX.fullmatch(row['sha256']):
            raise ValueError('Transport object differs from independently pinned original endpoint')
        if authorities[name]['algorithm'] == 'sha256' and row['sha256'] != authorities[name]['digest']:
            raise ValueError('Cannot replace an LFS object SHA via transport metadata')
        if name in META and row['sha256'] != META[name][2]: raise ValueError('Cannot replace published JSON SHA')
        names.add(name)
    if names != set(authorities): raise ValueError('Missing exact original object endpoint')
    return authorities, rows, tree_raw, release_raw


def load_manifest(path, digest, receiver):
    if not isinstance(digest, str) or not HEX.fullmatch(digest): raise ValueError('Control-channel manifest SHA required')
    raw = metadata(path)
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), digest): raise ValueError('Manifest control-channel SHA differs')
    data = parse(raw); check_manifest(data, receiver); return data


def serve(a):
    control_path(a.control)
    if not 10 <= a.ttl <= 3600: raise ValueError('Bounded transfer-only server TTL required')
    envelope = parse(metadata(a.control / 'receiver.json'))
    _, rows, _, _ = check_manifest(envelope, a.receiver)
    allow = parse(metadata(a.control / 'allow.json'))
    expected = {key: {**row, 'path': str((RELEASE if row['path'] in META else TRANSFORMER) / row['path'])} for key, row in rows.items()}
    if allow != expected: raise ValueError('Server allowlist is not exactly the selected original endpoints')
    objects = server.read_manifest(a.control / 'allow.json', [TRANSFORMER, RELEASE])
    server.exclusive_file(a.key); token = server.read_token(a.token)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(a.cert, a.key)
    deadline = time.monotonic() + a.ttl; peer = RECEIVERS[a.receiver][0]
    with server.PeerServer((SOURCE_IP, PORT), server.handler(objects, {peer}, token, deadline)) as http:
        http.peers, http.context, http.timeout = {peer}, context, 1
        print(json.dumps({'bind': SOURCE_IP, 'port': PORT, 'only_peer': peer, 'objects': len(objects), 'cert_sha256': sha256_file(a.cert)}), flush=True)
        while time.monotonic() < deadline: http.handle_request()


def preflight_receive(root, rows):
    outstanding = 0
    for row in rows.values():
        out = root / row['path']; partial = out.with_name(out.name + '.peer-partial')
        if out.resolve() != out or partial.resolve() != partial: raise ValueError('No symlink receiver paths')
        out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        for path in (out, partial):
            if path.exists() and (not path.is_file() or path.stat().st_size > row['bytes']):
                raise ValueError('Existing/partial object exceeds exact pinned size')
        if out.exists() and out.stat().st_size != row['bytes']: raise ValueError('Published incomplete object must not be overwritten')
        have = row['bytes'] if out.exists() else (partial.stat().st_size if partial.exists() else 0)
        outstanding += row['bytes'] - have
    return outstanding


def receive(a):
    if a.expect_host not in RECEIVERS or a.root != RECEIVERS[a.expect_host][1] or a.root.resolve() != a.root or not 1 <= a.workers <= 4:
        raise ValueError('Only the exact chosen receiver scratch and bounded workers')
    envelope = load_manifest(a.manifest, a.manifest_sha256, a.expect_host)
    authorities, rows, tree_raw, release_raw = check_manifest(envelope, a.expect_host)
    physical(a.cert)
    if a.cert.stat().st_size > 65536 or not HEX.fullmatch(a.cert_sha256) or sha256_file(a.cert) != a.cert_sha256: raise ValueError('TLS certificate pin differs')
    token = server.read_token(a.token)
    root = a.root; root.mkdir(mode=0o700, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077: raise ValueError('Receiver root must be owner-private')
    lock = os.open(root / 'tree-pull-active', os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outstanding = preflight_receive(root, rows)
        if shutil.disk_usage(root).free < outstanding + 6 * 2**30: raise ValueError('Insufficient private scratch')
        def work(item):
            key, row = item
            for attempt in range(3):
                try:
                    downloaded = pull(SOURCE_IP, PORT, a.cert, token, key, root / row['path'], row['bytes'], row['sha256'])
                except (OSError, EOFError, http.client.IncompleteRead):
                    if attempt == 2: raise
                    time.sleep(attempt + 1)
                else: break
            # Every small Git-blob object still meets its original identity after
            # SHA-authenticated transport; no Git->SHA authority substitution.
            if authorities[row['path']]['algorithm'] == 'git_blob_sha1':
                file_identity(root / row['path'], authorities[row['path']])
            return {'id': key, 'path': row['path'], 'downloaded_bytes': downloaded, 'verified_bytes': row['bytes']}
        results = []
        with ThreadPoolExecutor(max_workers=a.workers) as executor:
            futures = [executor.submit(work, item) for item in sorted(rows.items(), key=lambda item: -item[1]['bytes'])]
            for future in as_completed(futures):
                result = future.result(); results.append(result); print(json.dumps(result), flush=True)
        for name, raw in (('staged-tree.json', tree_raw), ('release-meta-staged-tree.json', release_raw)):
            path = root / name
            if path.exists():
                if metadata(path) != raw: raise ValueError('Existing authority receipt differs')
            else:
                with path.open('xb') as handle: handle.write(raw)
        report = {'scope': SCOPE, 'verified': True, 'host': a.expect_host, 'repository': REPO, 'revision': REVISION,
            'objects': len(results), 'transformer_bytes': TREE_BYTES, 'total_bytes': sum(row['bytes'] for row in rows.values()),
            'downloaded_bytes': sum(row['downloaded_bytes'] for row in results), 'manifest_sha256': a.manifest_sha256,
            'source_receipt_sha256': TREE_SHA, 'release_receipt_sha256': META_RECEIPT_SHA,
            'original_git_identity_reverified': True,
            'precision_conversion_run': False, 'tp_ready': False, 'trained_vsa_backend_available': False, 'service_enabled': False}
        receipt = root / 'verified-transfer.json'
        if receipt.exists():
            old = parse(metadata(receipt))
            if any(old.get(key) != report[key] for key in ('scope', 'host', 'repository', 'revision', 'manifest_sha256', 'source_receipt_sha256', 'objects', 'total_bytes')): raise ValueError('Existing completion receipt is another transfer')
            report['prior_completion_receipt_retained'] = True
        else:
            with receipt.open('x') as handle: json.dump(report, handle, indent=2)
        return report
    finally:
        os.close(lock)


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    s = sub.add_parser('source'); s.add_argument('--control', type=Path, required=True); s.add_argument('--receiver', choices=RECEIVERS, required=True)
    s = sub.add_parser('serve'); s.add_argument('--control', type=Path, required=True); s.add_argument('--receiver', choices=RECEIVERS, required=True)
    for name in ('cert', 'key', 'token'): s.add_argument('--' + name, type=Path, required=True)
    s.add_argument('--ttl', type=int, default=1800)
    s = sub.add_parser('receive'); s.add_argument('--expect-host', choices=RECEIVERS, required=True)
    for name in ('root', 'manifest', 'cert', 'token'): s.add_argument('--' + name, type=Path, required=True)
    for name in ('manifest-sha256', 'cert-sha256'): s.add_argument('--' + name, required=True)
    s.add_argument('--workers', type=int, default=3)
    a = p.parse_args(); os.umask(0o077)
    expected = a.expect_host if a.action == 'receive' else SOURCE_HOST
    if sys.platform != 'linux' or socket.gethostname() != expected: p.error('Only the explicitly designated source/receiver Linux host')
    if a.action == 'serve': serve(a)
    else: print(json.dumps(build(a.control, a.receiver) if a.action == 'source' else receive(a), sort_keys=True), flush=True)


if __name__ == '__main__': main()
