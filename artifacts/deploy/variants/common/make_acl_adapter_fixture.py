#!/usr/bin/env python3
"""Prepare capped peer-local inputs for the ACL real-projection-slice probe."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import struct
import sys

from adapter_tensor_smoke import checked_source

TARGETS = {"turbo": ("transformer_blocks.0.adaln_proj.linear", 16),
           "pika": ("transformer_blocks.0.attn.to_q", 128)}


def extract(path, profile, out):
    import torch
    from safetensors import safe_open

    torch.set_num_threads(2)
    stem, rank = TARGETS[profile]
    digest = checked_source(profile, path)
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        a = weights.get_slice(stem + ".lora_A.default.weight")
        b = weights.get_slice(stem + ".lora_B.default.weight")
        if a.get_shape()[0] != rank or b.get_shape()[1] != rank:
            raise ValueError("real factor rank differs from pinned contract")
        ta = a[:, :64].T.contiguous().half()
        tb = b[:64, :].T.contiguous().half()
    lhs = (((torch.arange(32 * 64, dtype=torch.float32) % 17) - 8) / 16).view(32, 64).half()
    first = (lhs.float() @ ta.float()).half()
    expected = (first.float() @ tb.float()).half()
    parts = [b"H3FP16v1", struct.pack("<IIII", 32, 64, rank, 64)]
    for t in (lhs, ta, tb, expected):
        if not torch.isfinite(t).all().item():
            raise ValueError("unexpected non-finite fixture tensor")
        parts.append(bytes(t.view(torch.uint8).flatten().tolist()))
    payload = b"".join(parts)
    if len(payload) > 64 * 1024:
        raise ValueError("bounded fixture size exceeded")
    with out.open("xb") as h:
        h.write(payload)
    return {"scope": "adapter_slice_fixture_not_e2e", "profile": profile, "tensor": stem,
            "weight_sha256": digest, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=TARGETS)
    p.add_argument("--expect-host", required=True)
    p.add_argument("--artifact", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if sys.platform != "linux" or socket.gethostname() != args.expect_host:
        p.error("not the named leased Linux source")
    print(json.dumps(extract(args.artifact, args.profile, args.out)), flush=True)


if __name__ == "__main__":
    main()
