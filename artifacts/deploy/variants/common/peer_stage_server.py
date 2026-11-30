#!/usr/bin/env python3
"""Serve explicitly chosen artifacts TLS-pinned to leased peers, then exit.

This is a short-lived staging utility, not a model endpoint. Run only on the
approved Linux source server. It has no directory listing, path resolution from
URLs, proxy support, or upload handler. Private certificate and bearer token
belong to the caller's scratch directory. Model bytes flow only peer to peer.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import ssl
import stat
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

TAILNET = ipaddress.ip_network("100.64.0.0/10")
TAG = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}\Z")
CHUNK = 2 * 1024 * 1024


def peer_address(value: str) -> str:
    address = ipaddress.ip_address(value)
    if address.version != 4 or address not in TAILNET:
        raise argparse.ArgumentTypeError("an exact Tailscale IPv4 address is required")
    return str(address)


def exclusive_file(path: Path) -> None:
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise ValueError("certificate key and token must be owner-only regular files")


def read_token(path: Path) -> str:
    exclusive_file(path)
    token = path.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ValueError("token file must contain exactly 32 random bytes in lowercase hex")
    return token


def read_manifest(path: Path, roots: list[Path]) -> dict:
    if path.stat().st_size > 1_000_000:
        raise ValueError("artifact allowlist is too large")
    with path.open(encoding="utf-8") as f:
        rows = json.load(f, object_pairs_hook=unique_pairs)
    if not isinstance(rows, dict) or not 1 <= len(rows) <= 256:
        raise ValueError("expected one through 256 named artifacts")
    parsed = {}
    for key, row in rows.items():
        if not TAG.fullmatch(key) or not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}:
            raise ValueError(f"bad allowlist entry: {key!r}")
        raw = Path(row["path"])
        target = raw.resolve(strict=True)
        if (not raw.is_absolute() or raw != target or not any(root in target.parents for root in roots)
                or target.suffix == ".partial"):
            raise ValueError(f"unsafe or unverified path: {key!r}")
        st = target.stat()
        if (not stat.S_ISREG(st.st_mode) or type(row["bytes"]) is not int or row["bytes"] != st.st_size
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])):
            raise ValueError(f"bad file metadata: {key!r}")
        parsed[key] = {"target": target, "length": st.st_size, "sha256": row["sha256"],
                       "device_inode": (st.st_dev, st.st_ino), "mtime_ns": st.st_mtime_ns}
    return parsed


def unique_pairs(rows):
    obj = {}
    for key, value in rows:
        if key in obj:
            raise ValueError("duplicate manifest key")
        obj[key] = value
    return obj


def byte_range(value: str | None, size: int) -> tuple[int, int, bool]:
    if value is None:
        return 0, size, False
    found = re.fullmatch(r"bytes=([0-9]{1,19})-([0-9]{0,19})", value)
    if not found:
        raise ValueError("unsupported Range format")
    start, stop = int(found[1]), int(found[2]) + 1 if found[2] else size
    if not 0 <= start < stop <= size:
        raise ValueError("Range outside file")
    return start, stop, True


def handler(allowlist, peers, token, deadline):
    class Transfer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, format, *args):
            # Never record bearer values, private path names, or request lines.
            return

        def do_HEAD(self):
            self.artifact(False)

        def do_GET(self):
            self.artifact(True)

        def artifact(self, body):
            if self.client_address[0] not in peers or not hmac.compare_digest(
                    self.headers.get("Authorization", "").encode(), b"Bearer " + token.encode("ascii")):
                self.send_error(403)
                return
            route = urlsplit(self.path)
            key = route.path.removeprefix("/artifact/")
            row = allowlist.get(key) if not route.query and route.path == f"/artifact/{key}" else None
            if row is None or time.monotonic() >= deadline:
                self.send_error(404)
                return
            try:
                start, end, resume = byte_range(self.headers.get("Range"), row["length"])
            except ValueError:
                self.send_error(416)
                return
            sent = 0
            try:
                with row["target"].open("rb") as file:
                    st = os.fstat(file.fileno())
                    if (st.st_dev, st.st_ino) != row["device_inode"] or (st.st_size, st.st_mtime_ns) != (
                            row["length"], row["mtime_ns"]):
                        self.send_error(409)
                        return
                    self.send_response(206 if resume else 200)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(end - start))
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("ETag", '"' + row["sha256"] + '"')
                    if resume:
                        self.send_header("Content-Range", f"bytes {start}-{end - 1}/{row['length']}")
                    self.end_headers()
                    if not body:
                        return
                    file.seek(start)
                    while sent < end - start and time.monotonic() < deadline:
                        block = file.read(min(CHUNK, end - start - sent))
                        if not block:
                            break
                        self.wfile.write(block)
                        sent += len(block)
            except OSError:
                pass  # Client will see a truncated stream and must verify SHA after any retry.
            finally:
                if body:
                    print(json.dumps({"peer": self.client_address[0], "artifact": key, "bytes_sent": sent,
                                      "range_start": start, "complete_response": sent == end - start}), flush=True)
    return Transfer


class PeerServer(ThreadingHTTPServer):
    daemon_threads = True

    def get_request(self):
        # Accept transport first, perform handshake in the worker so one peer
        # cannot monopolize the request loop. The socket timeout bounds it.
        raw, address = super().get_request()
        raw.settimeout(20)
        return raw, address

    def process_request_thread(self, connection, address):
        if address[0] not in self.peers:
            self.shutdown_request(connection)
            return
        try:
            conn = self.context.wrap_socket(connection, server_side=True)
        except (OSError, ssl.SSLError):
            self.shutdown_request(connection)
            return
        super().process_request_thread(conn, address)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-host", required=True)
    parser.add_argument("--bind", required=True, type=peer_address)
    parser.add_argument("--port", type=int, default=28421)
    parser.add_argument("--peer", required=True, type=peer_address, action="append")
    parser.add_argument("--root", required=True, type=Path, action="append")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cert", required=True, type=Path)
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--ttl", type=int, default=1800)
    args = parser.parse_args()
    if sys.platform != "linux" or socket.gethostname() != args.expect_host:
        parser.error("not the expected Linux staging source")
    if not 1024 <= args.port <= 65535 or not 10 <= args.ttl <= 3600 or len(set(args.peer)) > 4:
        parser.error("invalid port, TTL or peer limit")
    roots = [root.resolve(strict=True) for root in args.root]
    if any(root != raw or root == Path("/") or not root.is_dir() for root, raw in zip(roots, args.root)):
        parser.error("roots must be canonical durable private directories")
    exclusive_file(args.key)
    token = read_token(args.token_file)
    allowlist = read_manifest(args.manifest, roots)
    deadline = time.monotonic() + args.ttl
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(args.cert, args.key)
    with PeerServer((args.bind, args.port), handler(allowlist, set(args.peer), token, deadline)) as http:
        http.peers = set(args.peer)
        http.context = context
        http.timeout = 1
        print(json.dumps({"bind": args.bind, "port": args.port, "objects": len(allowlist),
                          "cert_file_sha256": hashlib.sha256(args.cert.read_bytes()).hexdigest()}), flush=True)
        while time.monotonic() < deadline:
            http.handle_request()


if __name__ == "__main__":
    main()
