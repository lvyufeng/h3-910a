"""Build an isolated copy of the R124-aligned H3 Qwen encoder.

The ts-217 serving tree contains the exact pre-R124 encoder. Its FP16
constructor option does not change three hardcoded BF16 I/O casts. Apply only
the already-executed R124 replacements to a new file. This tool never installs
the result into vLLM-Omni or starts a service.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEPLOYED_SHA256 = "7c22d98c28f4e93550fd3848bfc174121250259fdf50bcd2f7920f826acf311d"
R124_SHA256 = "0959895b778fc0900d785250b71279055d3940d975f3523909856072960f5026"
REPLACEMENTS = (
    (b"pixel_values.to(device, torch.bfloat16)", b"pixel_values.to(device, inputs_embeds.dtype)"),
    (b"pixel_values_videos.to(device, torch.bfloat16)", b"pixel_values_videos.to(device, inputs_embeds.dtype)"),
    (b"return hidden.to(torch.bfloat16)", b"return hidden.to(inputs_embeds.dtype)"),
)


def aligned_source(source: bytes) -> bytes:
    """Refuse unreviewed source trees; require the exact executed R124 result."""
    digest = hashlib.sha256(source).hexdigest()
    if digest != DEPLOYED_SHA256:
        raise ValueError(f"Unexpected encoder source SHA-256: {digest}; no changes applied")
    for old, new in REPLACEMENTS:
        if source.count(old) != 1:
            raise ValueError(f"Expected exactly one encoder cast matching {old!r}")
        source = source.replace(old, new, 1)
    if hashlib.sha256(source).hexdigest() != R124_SHA256:
        raise ValueError("Generated encoder does not match the executed R124 source")
    compile(source, "<R124-aligned encoder>", "exec", dont_inherit=True)
    return source


def build_candidate(source: Path, destination: Path) -> None:
    data = aligned_source(source.read_bytes())
    # O_EXCL refuses an existing file, hard link, or symlink. The caller chooses
    # a new file in the experiment's private directory, not the serving tree.
    with destination.open("xb") as out:
        out.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_candidate(args.source, args.output)
    print(json.dumps({"before_sha256": DEPLOYED_SHA256, "candidate_sha256": R124_SHA256,
                      "changed_casts": len(REPLACEMENTS), "installed": False}))


if __name__ == "__main__":
    main()
