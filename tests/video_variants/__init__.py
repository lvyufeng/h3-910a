"""Offline evidence tooling for MiniMax-H3 video-variant evaluation.

This package is deliberately **stdlib-only, offline and read-only with respect to
the outside world**:

* it never opens a socket, never imports ``torch``/``numpy``/``requests``;
* it never launches a model, claims a host, or touches a GPU/NPU;
* it never moves weights, activations or media; receipts carry hashes and
  scalars only, and blind-review packets carry opaque tokens;
* every function that could look like an execution path is a *planner* that
  returns JSON for an operator (root) to run, never a launcher.

The purpose is to make two kinds of comparison honest and reproducible:

1. **Throughput / latency** across variants, resolutions (480p/768p), requested
   durations (5s/10s) and same-card concurrency (1/2/4), with cold-vs-cached
   state separated, latency vs service vs queue separated, and concurrency only
   claimed when the measured intervals actually overlapped on one card.
2. **Quality** as a randomised, blind A/B over *evidence IDs*: media stays on
   the server; reviewers see an opaque token and a score sheet, and the
   variant mapping is revealed only after the sheet is complete.

Modules
-------
``schema``        receipt schema, validation, canonical hashing
``aggregate``     load/dedupe/group receipts, percentiles, throughput, overlap
``gates``         pre-registered throughput/quality/speedup verdicts
``blind_review``  blind packet creation, score ingestion, agreement statistics
``plan``          bounded run-matrix planner (never executes)
``provenance``    local artifact hashing + no-offload proof record validation
``deploy_receipt`` strict first-local A/V deploy receipt (declared-unsigned contract)
``fixtures``      synthetic receipts/receipt-consistent data for tests and demos
``cli``           ``python -m tests.video_variants.cli ...``

Run the tests with::

    python -m unittest discover -s tests/video_variants -p 'test_*.py' -v
"""

from __future__ import annotations

__all__ = [
    "aggregate",
    "blind_review",
    "cli",
    "deploy_receipt",
    "fixtures",
    "gates",
    "plan",
    "provenance",
    "schema",
]

__version__ = "1.0.0"