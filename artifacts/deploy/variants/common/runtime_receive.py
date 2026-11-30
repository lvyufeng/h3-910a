#!/usr/bin/env python3
"""Receive a compiled ARM serving runtime in a new, private host directory.

The expected peer must be the authorized source. Unlike a generic archive
extractor, this accepts only files below a few named components, reconciles
all per-file digests, and rejects devices, FIFOs and links escaping the bundle.
No models, user state, caches, host keys or production config belong here.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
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

ROOTS = {"site", "omni", "fa", "compiler"}
LIMIT_BYTES = 32 * 1024**3
MAX_FILES = 160_000
BUFFER = 4 * 1024 * 1024
TEMPORARY_SUFFIXES = (".pyc", ".pyo", ".lock", ".partial", ".safetensors", ".pth", ".gguf", ".pt", ".bin", ".ckpt")


def canonical(value):
    if not isinstance(value, str) or "\\" in value or "\x00" in value:
        raise ValueError("invalid member path")
    p = PurePosixPath(value)
    if value != p.as_posix() or p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] not in ROOTS:
        raise ValueError(f"member outside runtime layout: {value!r}")
    if any(s.startswith('.') or s in {"__pycache__", "credentials", "hf_cache"} for s in p.parts):
        raise ValueError(f"unwanted member: {value!r}")
    return p


def link_target(path, target):
    t = PurePosixPath(target)
    if not target or t.is_absolute() or "\\" in target or "\x00" in target:
        raise ValueError("invalid runtime symlink")
    resolved = list(path.parts[:-1])
    for piece in t.parts:
        if piece == "..":
            if len(resolved) <= 1:
                raise ValueError("runtime symlink escapes its component")
            resolved.pop()
        elif piece != ".":
            resolved.append(piece)
    p = canonical("/".join(resolved))
    if p.parts[0] != path.parts[0]:
        raise ValueError("runtime symlink crosses components")
    return p


def receive(file, out):
    seen = {}
    ghosts = []
    total = 0
    manifest = None
    # Expose the gzip stream so the footer and any final block padding are
    # validated before publishing a receipt. The TLS sender closes its write
    # side after writing the complete gzip member.
    with gzip.GzipFile(fileobj=file, mode='rb') as decoded, tarfile.open(fileobj=decoded, mode="r|") as archive:
        for item in archive:
            if manifest is not None:
                raise ValueError("member after the final manifest")
            if item.name == "runtime-source-manifest.json":
                if not item.isfile() or item.size > 40 * 1024**2:
                    raise ValueError("invalid source manifest")
                stream = archive.extractfile(item)
                manifest = json.load(stream)
                continue
            p = canonical(item.name)
            path = out.joinpath(*p.parts)
            if str(p) in seen or len(seen) >= MAX_FILES:
                raise ValueError("duplicate or excessive runtime entries")
            parent = path.parent
            if out != parent and (not parent.is_dir() or parent.is_symlink() or out not in parent.resolve().parents and parent.resolve() != out):
                raise ValueError("parent directories must appear first and be regular")
            if path.exists() or path.is_symlink():
                raise ValueError("refusing to reuse an existing runtime path")
            if item.isdir():
                path.mkdir(mode=0o700)
                seen[str(p)] = {"type": "directory"}
            elif item.issym():
                target = link_target(p, item.linkname)
                # Install links only after files, so a member cannot traverse a
                # previously extracted alias while the receive is in progress.
                ghosts.append((path, item.linkname, target))
                seen[str(p)] = {"type": "symlink", "target": item.linkname}
            elif item.isfile() and not p.name.endswith(TEMPORARY_SUFFIXES):
                total += item.size
                if total > LIMIT_BYTES or item.size > 5 * 1024**3:
                    raise ValueError("runtime stream exceeds its byte cap")
                digest = hashlib.sha256()
                n = 0
                with archive.extractfile(item) as stream, path.open("xb") as writer:
                    while True:
                        block = stream.read(BUFFER)
                        if not block:
                            break
                        n += len(block)
                        writer.write(block)
                        digest.update(block)
                if n != item.size:
                    raise ValueError("truncated runtime archive")
                if item.mode & 0o111:
                    path.chmod(0o700)
                seen[str(p)] = {"type": "file", "bytes": n, "sha256": digest.hexdigest()}
            else:
                raise ValueError(f"unsupported archive member: {item.name}")
        trailer = decoded.read(10240)
        if trailer.strip(b'\x00') or decoded.read(1):
            raise ValueError('unexpected data after the last tar member')
    if not isinstance(manifest, dict) or manifest.get("files") != seen or manifest.get("source_host") != "ascend87":
        raise ValueError("source/target file digests or source host do not match")
    if not {"site", "omni", "fa"}.issubset(seen):
        raise ValueError("required runtime components absent")
    for path, relative, target in ghosts:
        if str(target) not in seen:
            raise ValueError("runtime symlink has no included target")
        path.symlink_to(relative)
    for path, _, target in ghosts:
        realpath = path.resolve(strict=True)
        if realpath != out.joinpath(*target.parts).resolve(strict=True) or (out != realpath and out not in realpath.parents):
            raise ValueError("runtime symlink resolves outside the finished bundle")
    with (out / "runtime-source-manifest.json").open("x") as f:
        json.dump(manifest, f, ensure_ascii=True, sort_keys=True)
        f.write("\n")
    receipt = {"scope": "runtime_only_no_model_bytes", "host": socket.gethostname(), "entries": len(seen),
               "uncompressed_bytes": total, "manifest_sha256": hashlib.sha256(
                   (out / "runtime-source-manifest.json").read_bytes()).hexdigest()}
    with (out / "runtime-receipt.json").open("x") as f:
        json.dump(receipt, f)
        f.write("\n")
    return receipt


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expect-host", required=True, choices=("ascend88", "ascend58"))
    p.add_argument("--out", required=True, type=Path, help="new private durable directory")
    p.add_argument("--from-file", type=Path, help="already staged file; otherwise a bound TLS listener")
    p.add_argument("--listen", default="")
    p.add_argument("--port", type=int, default=28429)
    p.add_argument("--cert", type=Path)
    p.add_argument("--key", type=Path)
    p.add_argument("--token", type=Path, help="secret file path, not the secret itself")
    return p


def main():
    p = parser()
    args = p.parse_args()
    if sys.platform != "linux" or socket.gethostname() != args.expect_host:
        p.error("not the named target")
    out = args.out
    if (not out.is_absolute() or out.resolve() != out or out.exists() or out.is_symlink()
            or not out.parent.is_dir() or not 1024 <= args.port <= 65535):
        p.error("invalid output or private port")
    os.umask(0o077)
    out.mkdir(mode=0o700)
    if args.from_file is not None:
        with args.from_file.open("rb") as f:
            result = receive(f, out)
    else:
        fixed = {"ascend88": "100.86.239.30", "ascend58": "100.65.44.54"}
        if args.listen != fixed[args.expect_host] or not all((args.cert, args.key, args.token)):
            p.error("listener needs exact tailnet bind, certificate, key and token")
        secret = args.token.read_bytes().strip()
        if not re.fullmatch(rb"[a-f0-9]{64}", secret):
            p.error("invalid short-lived authenticator")
        if any(x.lstat().st_uid != os.getuid() or x.lstat().st_mode & 0o077 for x in (args.key, args.token)):
            p.error("key/token must be private")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(args.cert, args.key)
        deadline = time.monotonic() + 180
        with socket.create_server((args.listen, args.port), backlog=2) as server:
            print(json.dumps({"listen": args.listen, "port": args.port, "purpose": "runtime-only"}), flush=True)
            while True:
                server.settimeout(max(1, deadline - time.monotonic()))
                conn, peer = server.accept()
                if peer[0] == "100.98.76.27":
                    break
                conn.close()
                if time.monotonic() >= deadline:
                    raise TimeoutError("no authorized source connected")
            with conn:
                conn.settimeout(120)
                with context.wrap_socket(conn, server_side=True) as tls:
                    with tls.makefile("rb") as f:
                        if not hmac.compare_digest(f.readline(66), secret + b"\n"):
                            raise ValueError("unauthorized source token")
                        result = receive(f, out)
                    # Every replica independently writes and reports the same
                    # manifest digest after gzip/footer/asset validation.
                    # There is no in-band ack after the sender half-closes.
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
