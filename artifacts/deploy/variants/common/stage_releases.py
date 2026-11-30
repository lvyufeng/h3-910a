#!/usr/bin/env python3
"""Stage selected public release artifacts on the designated server, not a client.

The pinned tree supplies file sizes and LFS digests; independently pinned hashes
are required for the named adapters. No token, proxy, model code execution or
license acceptance is automated. Small Git blobs are verified against their
Git object IDs. Files are published only after completing checksum validation.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import time
from urllib import error, parse, request

HUBS = ("huggingface.co", "hf-mirror.com")


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    prefix: str = ""
    picked: tuple[tuple[str, str], ...] = ()


SOURCES = {
    "lightx2v": Source("lightx2v/Minimax-h3-Turbo", "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e", picked=(
        ("minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors", "1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c"),
        ("minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors", "4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39"),
    )),
    'fasth3-v2-transformer': Source('FastVideo/FastVideo-FastH3-8-Step-V2', '3da2ddfe1954d9cda4c05b643dc0f26007a655c5', 'transformer'),
    'fasth3-v2-release-meta': Source('FastVideo/FastVideo-FastH3-8-Step-V2', '3da2ddfe1954d9cda4c05b643dc0f26007a655c5', picked=(
        ('fastvideo_inference.json', 'git_blob_sha1:135da311f7abfb4fd4036dfe7466b3b72b963e12'),
        ('modular_model_index.json', 'git_blob_sha1:7d45517bfd81aa1201521f5bfdcbc3bbf12fced1'),
    )),
    "hyperflow": Source("VideoRebirthAI/hyperflow-h3-flash", "6834923e1a9ca4d15a2349a622b6677bea1404cb", "fl2va_bf16"),
    "pika-fl2va": Source("Pika-Labs/Pika-H3-Flex", "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56", "fl2va", picked=(
        ("fl2va/adapter.safetensors", "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327"),
    )),
    "pika-ref2va": Source("Pika-Labs/Pika-H3-Flex", "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56", "ref2va", picked=(
        ("ref2va/adapter.safetensors", "eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5"),
    )),
    "pika-base-fl2va": Source("MiniMaxAI/MiniMax-H3", "42ed227ee7df40d41602854ae760620d6eb651fe", "FL2VA"),
    "pika-base-ref2va": Source("MiniMaxAI/MiniMax-H3", "42ed227ee7df40d41602854ae760620d6eb651fe", "Ref2VA"),
    "larry-v4": Source("larryvrh/MiniMax-H3-Turbo-Lora", "43a74557ac3f6539db8e0f2a959d03feb7a81480", picked=(
        ("minimax_h3_turbo_v4_step600_ema.safetensors", "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"),
    )),
    "singularity-v2": Source("WarmBloodAban/Minimax-h3_Singularity", "1259cf16cd0b655ba691a32fb46a409142762972", picked=(
        ("Minimax-h3_Singularity_ref2va_v2_bf16.safetensors", "38a30cbf0f29fe143a9a8f3508136b8d437b7b8f71ec93a74fed8bea3333c739"),
    )),
}


def relative(value):
    parts = PurePosixPath(value)
    if (str(parts) != value or parts.is_absolute() or ".." in parts.parts or not parts.parts
            or not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_\.\-]*", x) for x in parts.parts)):
        raise ValueError(f"Unexpected path in locked tree: {value!r}")
    return parts


class HTTPSRedirects(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, hdrs, newurl):
        parts = parse.urlsplit(newurl)
        if parts.scheme != "https" or parts.username is not None:
            raise ValueError("Refusing non-HTTPS or credentialed redirect")
        return super().redirect_request(req, fp, code, msg, hdrs, newurl)


def opener():
    return request.build_opener(request.ProxyHandler({}), HTTPSRedirects())


def objects(source, hub):
    path = f"https://{hub}/api/models/{source.repo}/tree/{source.revision}"
    if source.prefix:
        path += "/" + source.prefix
    with opener().open(path + "?recursive=true&expand=false", timeout=25) as res:
        data = res.read(8 * 1024 * 1024 + 1)
        if len(data) > 8 * 1024 * 1024 or res.headers.get("link"):
            raise ValueError("Unbounded or paginated checkpoint tree")
        rows = json.loads(data)
    wanted = dict(source.picked)
    result = {}
    for row in rows:
        if row.get("type") != "file":
            continue
        name = row["path"]
        if wanted and name not in wanted:
            continue
        relative(name)
        if source.prefix and not name.startswith(source.prefix + "/"):
            raise ValueError(f"Out-of-scope tree path: {name}")
        if name in result:
            raise ValueError(f"Duplicate tree entry: {name}")
        size = row["size"]
        lfs = row.get("lfs")
        max_object = 64 * 1024**3 if source.repo == 'WarmBloodAban/Minimax-h3_Singularity' and name in wanted else 20 * 1024**3
        if type(size) is not int or not 0 <= size <= max_object:
            raise ValueError(f"Unexpected file size: {name}")
        if lfs:
            algo, digest = "sha256", lfs["oid"]
            if lfs.get("size") != size or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError(f"Invalid LFS object: {name}")
        else:
            algo, digest = "git_blob_sha1", row["oid"]
            if not re.fullmatch(r"[a-f0-9]{40}", digest) or size > 64 * 1024**2:
                raise ValueError(f"Invalid Git object: {name}")
        if name in wanted:
            required = wanted[name]
            digest_pin = ('git_blob_sha1', required.partition(':')[2]) if required.startswith('git_blob_sha1:') else ('sha256', required)
            if (algo, digest) != digest_pin:
                raise ValueError(f"Object hash disagrees with the pinned release: {name}")
        result[name] = (size, algo, digest)
    if not result or (wanted and set(result) != set(wanted)):
        raise ValueError("One or more expected files are missing")
    return result


def checked(path, spec):
    size, algo, digest = spec
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        return False
    hasher = hashlib.new("sha256" if algo == "sha256" else "sha1")
    if algo == "git_blob_sha1":
        hasher.update(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            hasher.update(block)
    return hasher.hexdigest() == digest


def fetch(source, hub, dest, name, spec):
    target = dest / relative(name)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if dest not in target.parent.resolve().parents and target.parent.resolve() != dest:
        raise ValueError(f"Path escapes destination: {name}")
    size = spec[0]
    temp = target.with_name(target.name + ".partial")
    if target.exists() or target.is_symlink():
        if not checked(target, spec):
            raise ValueError(f"Refusing to overwrite an existing unverified object: {name}")
        return
    if temp.is_symlink() or (temp.exists() and not temp.is_file()):
        raise ValueError(f"Invalid partial path for {name}")
    base_url = f"https://{hub}/{source.repo}/resolve/{source.revision}/{parse.quote(name)}"
    url = base_url + "?download=true"
    for attempt in range(3):
        have = temp.stat().st_size if temp.exists() else 0
        if have > size:
            raise ValueError(f"Oversize partial file: {name}")
        if have == size and temp.exists():
            break
        headers = {"Cache-Control": "no-cache", "User-Agent": "h3-variant-stage-release"}
        if have:
            headers["Range"] = f"bytes={have}-{size - 1}"
        try:
            with opener().open(request.Request(url, headers=headers), timeout=45) as res:
                if have and (res.status != 206 or res.headers.get("Content-Range") != f"bytes {have}-{size - 1}/{size}"):
                    raise ValueError(f"Server ignored or changed requested resume range: {name}")
                if not have and res.status != 200:
                    raise ValueError(f"Unexpected initial HTTP status {res.status}: {name}")
                with temp.open("ab" if have else "xb") as f:
                    while True:
                        block = res.read(4 * 1024**2)
                        if not block:
                            break
                        if f.tell() + len(block) > size:
                            raise ValueError(f"Response exceeds pinned size: {name}")
                        f.write(block)
            if temp.stat().st_size == size:
                break
        except (OSError, error.URLError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    if not checked(temp, spec):
        raise ValueError(f"Incomplete or SHA/object mismatch (kept as partial): {name}")
    # Avoid replacing an unexpected existing object even under concurrent runs.
    os.link(temp, target)
    temp.unlink()
    print(f"verified {name} ({size} bytes)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=SOURCES)
    p.add_argument("--root", required=True, type=Path, help="private durable server directory")
    p.add_argument("--expect-host", required=True, help="exact Linux hostname already authorized for download")
    p.add_argument("--hub", choices=HUBS, default="huggingface.co")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    p.add_argument("--max-gib", type=int, required=True, choices=range(1, 301))
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    if os.uname().sysname != "Linux" or socket.gethostname() != args.expect_host:
        p.error("not the designated Linux staging server")
    if args.root.is_symlink() or not args.root.is_absolute() or args.root.resolve() != args.root:
        p.error("use an absolute canonical private root")
    source = SOURCES[args.profile]
    selected = objects(source, args.hub)
    total = sum(row[0] for row in selected.values())
    if total > args.max_gib * 1024**3:
        p.error(f"pinned request is {total} bytes, over explicit size cap")
    manifest = {"repository": source.repo, "revision": source.revision, "total_bytes": total,
                "objects": {key: {"bytes": val[0], "algorithm": val[1], "digest": val[2]} for key, val in selected.items()}}
    print(json.dumps({"profile": args.profile, "revision": source.revision, "files": len(selected), "bytes": total}), flush=True)
    if args.plan_only:
        return
    os.umask(0o077)
    root = args.root
    if not root.exists():
        root.mkdir(mode=0o700)
    if (root.stat().st_mode & 0o077) or root.stat().st_uid != os.getuid():
        p.error("destination root must belong to effective user and have no group/other permissions")
    dest = root / args.profile
    dest.mkdir(mode=0o700, exist_ok=True)
    if dest.is_symlink() or not dest.is_dir():
        p.error("profile directory must not be a symlink")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda item: fetch(source, args.hub, dest, *item), selected.items()))
    receipt = dest / "staged-tree.json"
    if receipt.exists():
        if receipt.is_symlink() or json.loads(receipt.read_text()) != manifest:
            p.error("existing stage receipt is not this exact pinned tree")
    else:
        with receipt.open("x") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
    print(f"complete {args.profile}: {len(selected)} verified objects, {total} bytes", flush=True)


if __name__ == "__main__":
    main()
