#!/usr/bin/env python3
"""Pull one allowlisted artifact from a pinned peer without client/Mac relay.

Only the approved Linux target should run this command. The public TLS
certificate and a short-lived token are provided over an existing, separately
verified control channel. Resumes are allowed only when status and the exact
Content-Range agree with the caller's pinned size and target is unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path
import re
import socket
import ssl
import sys

from peer_stage_server import CHUNK, TAG, peer_address, read_token


def sha256_file(path):
    out = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            out.update(block)
    return out.hexdigest()


def pull(source, port, cert, token, artifact, out, size, digest):
    if out.is_symlink() or any(p.is_symlink() for p in out.parents):
        raise ValueError("destination and parents must not be symlinks")
    if out.exists():
        if not out.is_file() or out.stat().st_size != size or not hmac.compare_digest(sha256_file(out), digest):
            raise ValueError("existing destination does not match pinned size/SHA")
        return 0
    partial = out.with_name(out.name + ".peer-partial")
    if partial.is_symlink() or (partial.exists() and not partial.is_file()):
        raise ValueError("invalid partial path")
    have = partial.stat().st_size if partial.exists() else 0
    if have > size:
        raise ValueError("partial file exceeds pinned size")
    if have < size or not partial.exists():
        context = ssl.create_default_context(cafile=str(cert))
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        conn = http.client.HTTPSConnection(source, port, context=context, timeout=90)
        headers = {"Authorization": "Bearer " + token}
        if have:
            headers["Range"] = f"bytes={have}-{size - 1}"
        try:
            conn.request("GET", f"/artifact/{artifact}", headers=headers)
            response = conn.getresponse()
            if response.status != (206 if have else 200):
                raise ValueError(f"unexpected peer response: HTTP {response.status}")
            if have and response.getheader("Content-Range") != f"bytes {have}-{size - 1}/{size}":
                raise ValueError("peer Content-Range does not match the requested resume")
            if response.getheader("Content-Length") != str(size - have) or response.getheader("ETag") != f'"{digest}"':
                raise ValueError("peer size or pinned ETag mismatch")
            with partial.open("ab" if have else "xb") as f:
                if f.tell() != have:
                    raise ValueError("partial was concurrently modified")
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    if f.tell() + len(block) > size:
                        raise ValueError("peer exceeded pinned length")
                    f.write(block)
        finally:
            conn.close()
    if partial.stat().st_size != size or not hmac.compare_digest(sha256_file(partial), digest):
        raise ValueError("incomplete or SHA mismatch; partial cannot be loaded")
    os.link(partial, out)
    partial.unlink()
    return size - have


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-host", required=True)
    parser.add_argument("--source", type=peer_address, required=True)
    parser.add_argument("--port", type=int, default=28421)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--cert-sha256", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sys.platform != "linux" or socket.gethostname() != args.expect_host:
        parser.error("not the named authorized Linux target")
    if not 1024 <= args.port <= 65535 or not 0 < args.size <= 24 * 1024**3:
        parser.error("invalid port or artifact size")
    if not TAG.fullmatch(args.artifact) or not re.fullmatch(r"[0-9a-f]{64}", args.sha256):
        parser.error("invalid artifact ID or SHA-256")
    if not args.out.is_absolute() or args.out.resolve() != args.out or not args.out.parent.is_dir():
        parser.error("destination must be an absolute canonical path within private scratch")
    owner = args.out.parent.stat()
    if owner.st_uid != os.getuid() or owner.st_mode & 0o077:
        parser.error("destination directory must be private and owned by the calling user")
    if (not args.cert.is_file() or args.cert.stat().st_size > 65_536
            or not hmac.compare_digest(sha256_file(args.cert), args.cert_sha256)):
        parser.error("control-plane certificate fingerprint mismatch")
    token = read_token(args.token_file)
    os.umask(0o077)
    nbytes = pull(args.source, args.port, args.cert, token, args.artifact, args.out, args.size, args.sha256)
    print(json.dumps({"artifact": args.artifact, "received_bytes": nbytes, "verified_bytes": args.size,
                      "published_sha256": args.sha256}))


if __name__ == "__main__":
    main()
