#!/usr/bin/env python3
"""Export a VSA reference golden case as JSON for host-side comparison.

Usage::

    python3 artifacts/deploy/variants/fastvideo/golden_export.py --out /tmp/vsa_golden.json

The host feeds ``q``/``k``/``v`` (nested lists, ``[seq][heads][dim]``) through the
trained VSA operator, wraps the result as a nested list, and compares it with
``output`` using ``vsa_reference.compare_nested``.  The selection policy in the
golden case is the documented *reference* policy, so agreement proves the
operator reproduces the block-sparse masked-softmax contract for that selection;
it does not by itself prove the upstream tile score.

No weights, no network, no torch/numpy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import vsa_reference  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="destination JSON path")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--sparsity", type=float, default=0.8)
    parser.add_argument("--tile-size", type=int, default=64)
    parser.add_argument("--rounding", default="round_half_up")
    args = parser.parse_args(argv)

    case = vsa_reference.golden_case(
        seq_len=args.seq_len,
        heads=args.heads,
        dim=args.dim,
        sparsity=args.sparsity,
        tile_size=args.tile_size,
        rounding=args.rounding,
    )
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(case, sort_keys=True), encoding="utf-8")
    print(f"wrote {destination} "
          f"({len(case['selection'])} query blocks, keep={case['keep_blocks']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())