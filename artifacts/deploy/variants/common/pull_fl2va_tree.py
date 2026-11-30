#!/usr/bin/env python3
"""Verify and stage a complete pinned MiniMax-H3 FL2VA tree in private cache.

Only external source-side metadata and the ephemeral authentication material
may be conveyed separately; this receiver pulls all model bytes directly.
Implements bounded per-object resume and never publishes a complete-tree
receipt until all 81 original objects on this host have passed SHA checks.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import hashlib
import hmac
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import sys
import time

from peer_stage_pull import pull, sha256_file
from peer_stage_server import read_token, unique_pairs

BASE_REV = "0919fb684102ef115126612f3fbb84d1027e7317"
BASE_BYTES = 144051182625
PARTS = {"transformer", "text_encoder", "processor", "tokenizer", "audio_vae", "video_vae"}
ALLOWED = {"ascend88": "/data2", "ascend58": "/home"}


def pinned_tree(source):
    p = Path(source)
    if p.is_symlink() or not p.is_file() or p.stat().st_size > 1 << 20:
        raise ValueError("no bounded canonical tree manifest")
    raw = json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
    if not isinstance(raw, dict) or set(raw) != {f"base{i:03d}" for i in range(81)}:
        raise ValueError("incorrect ID census for the native FL2VA tree")
    used = set()
    total = 0
    for name, row in raw.items():
        f = row.get("path")
        if not isinstance(f, str) or set(row) != {"path", "bytes", "sha256"}:
            raise ValueError(f"incomplete object {name}")
        rel = PurePosixPath(f)
        is_pinned_vae_source = f in {"FL2VA/video_vae/source/config.json", "FL2VA/video_vae/source/model.safetensors"}
        if (str(rel) != f or rel.is_absolute() or (len(rel.parts) not in (2, 3) and not is_pinned_vae_source)
                or rel.parts[0] != "FL2VA"
                or not all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", s) for s in rel.parts)
                or (len(rel.parts) == 2 and rel.name != "model_index.json")
                or (len(rel.parts) == 3 and rel.parts[1] not in PARTS)
                or f in used or rel.name.endswith(".partial")):
            raise ValueError(f"out-of-scope or duplicate native path: {f}")
        size, expected = row["bytes"], row["sha256"]
        if type(size) is not int or not 0 < size <= 24 * 1024**3 or not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError(f"invalid object {name}")
        total += size
        used.add(f)
    covered = {PurePosixPath(f).parts[1] for f in used if len(PurePosixPath(f).parts) == 3}
    if total != BASE_BYTES or "FL2VA/model_index.json" not in used or covered != PARTS:
        raise ValueError("tree does not match the verified FL2VA release")
    return raw


def validate_space(root, manifest):
    outstanding = 0
    for row in manifest.values():
        out = root / row["path"]
        part = out.with_name(out.name + ".peer-partial")
        for p in (out, part, out.parent):
            if p.is_symlink():
                raise ValueError("no symlinks in target model tree")
        if out.is_file():
            size = out.stat().st_size
            if size != row["bytes"]:
                raise ValueError("existing target has a wrong size")
        else:
            have = part.stat().st_size if part.is_file() else 0
            if have > row["bytes"]:
                raise ValueError("partial overflows pinned length")
            outstanding += row["bytes"] - have
    if shutil.disk_usage(root).free < outstanding + 8 * 1024**3:
        raise ValueError("insufficient durable scratch for missing files")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expect-host", required=True, choices=ALLOWED)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--cert", required=True, type=Path)
    p.add_argument("--cert-sha256", required=True)
    p.add_argument("--token", required=True, type=Path)
    p.add_argument("--port", type=int, default=28430)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if sys.platform != "linux" or socket.gethostname() != a.expect_host:
        p.error("run on the named leased NPU receiver")
    if not a.root.is_absolute() or a.root.resolve() != a.root or a.root.parent != Path(ALLOWED[a.expect_host]):
        p.error("use a canonical private root on the designated persistent mount")
    if not (1 <= a.workers <= 5 and 1024 <= a.port <= 65535):
        p.error("invalid private port or worker count")
    manifest = pinned_tree(a.manifest)
    if not hmac.compare_digest(sha256_file(a.manifest), a.manifest_sha256):
        p.error("control-plane tree checksum differs")
    if not a.cert.is_file() or a.cert.stat().st_size > 65_536 or not hmac.compare_digest(
            sha256_file(a.cert), a.cert_sha256):
        p.error("control-plane certificate checksum differs")
    secret = read_token(a.token)
    os.umask(0o077)
    a.root.mkdir(mode=0o700, exist_ok=True)
    if a.root.is_symlink() or a.root.stat().st_uid != os.getuid() or a.root.stat().st_mode & 0o077:
        p.error("private root must belong to the caller")
    claim = a.root / "tree-pull-active"
    # A signal may interrupt Python before finally. Lock a fixed inode rather
    # than using the existence of a stale file as ownership.
    import fcntl
    fd = os.open(claim, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RuntimeError("another transfer owns this destination") from exc
    receipt = a.root / "verified-tree.json"
    result = {"scope": "direct_host_model_transfer_not_e2e", "verified": True, "host": a.expect_host,
              "repo": "MiniMaxAI/MiniMax-H3", "revision": BASE_REV, "partition": "FL2VA", "objects": len(manifest),
              "bytes": BASE_BYTES, "pinned_manifest_sha256": a.manifest_sha256}
    try:
        validate_space(a.root, manifest)
        for row in manifest.values():
            (a.root / row["path"]).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Pull larger files first while also providing ordered independent work for
        # each thread. Failures leave resumable partial files, never a release.
        items = sorted(manifest.items(), key=lambda row: (-row[1]["bytes"], row[0]))
        def worker(item):
            name, row = item
            size, digest = row["bytes"], row["sha256"]
            for attempt in range(3):
                try:
                    transferred = pull("100.64.122.53", a.port, a.cert, secret, name, a.root / row["path"], size, digest)
                except (OSError, EOFError, http.client.IncompleteRead) as exc:
                    if attempt == 2:
                        raise
                    print(json.dumps({"object": name, "retry_type": type(exc).__name__}), flush=True)
                    time.sleep(attempt + 1)
                else:
                    print(json.dumps({"object": name, "direct_bytes": transferred, "verified_bytes": size}), flush=True)
                    return transferred
            raise AssertionError("unreachable")
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for future in as_completed([pool.submit(worker, item) for item in items]):
                future.result()
        if receipt.exists():
            if receipt.is_symlink() or json.loads(receipt.read_text(encoding="utf-8")) != result:
                raise ValueError("previous stage receipt differs")
        else:
            with receipt.open("x") as f:
                json.dump(result, f, sort_keys=True)
                f.write("\n")
        print(json.dumps(result, sort_keys=True), flush=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
