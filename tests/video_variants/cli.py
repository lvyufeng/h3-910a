"""Command line entry point for the offline variant-evaluation harness.

All commands read local JSON and print or write local JSON. There is no network
code path in this package. Typical operator flow::

    # 1. plan a bounded matrix (never executes anything)
    python -m tests.video_variants.cli plan --matrix matrix.json --out plan.json

    # 2. after runs, aggregate receipts
    python -m tests.video_variants.cli aggregate --receipts run/*.json --format table

    # 3. evaluate the pre-registered gates
    python -m tests.video_variants.cli gates --receipts run/*.json --spec spec.json

    # 3b. strict first-local A/V deploy receipt (declared-unsigned)
    python -m tests.video_variants.cli deploy-check --receipt deploy.json \
        [--spec expected_spec.json]

    # 4. blind review (packet + key are written to separate files)
    python -m tests.video_variants.cli blind make --items items.json \
        --seed 7 --packet-out packet.json --key-out key.json --sheet-out sheet.csv
    python -m tests.video_variants.cli blind score --packet packet.json \
        --key key.json --scores scores.json --out report.json

Exit codes: 0 success, 2 usage/validation error, 3 gate evaluation did not pass
(useful for CI), 4 blind-contract violation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import aggregate, blind_review, deploy_receipt, gates, plan, schema

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_GATE_BLOCKED = 3
EXIT_BLIND = 4


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: str | None, payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if path is None:
        sys.stdout.write(text)
    else:
        Path(path).write_text(text, encoding="utf-8")


def _receipts(paths: Sequence[str]) -> list[dict[str, Any]]:
    return schema.load_receipts(paths)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_demo(args: argparse.Namespace) -> int:
    receipts = [schema.validate_receipt(item) for item in _fixtures().demo_receipts()]
    _write_json(args.out, receipts)
    return EXIT_OK


def _fixtures():
    from . import fixtures

    return fixtures


def cmd_aggregate(args: argparse.Namespace) -> int:
    receipts = _receipts(args.receipts)
    result = aggregate.aggregate(
        receipts,
        min_samples=args.min_samples,
        min_p95_samples=args.min_p95_samples,
        window_s=args.window_s,
    )
    if args.format == "table":
        sys.stdout.write(aggregate.format_table(result) + "\n")
        if args.out:
            _write_json(args.out, result)
    else:
        _write_json(args.out, result)
    return EXIT_OK


def cmd_gates(args: argparse.Namespace) -> int:
    receipts = _receipts(args.receipts)
    result = aggregate.aggregate(receipts)
    spec = _load_json(args.spec)
    if not isinstance(spec, Mapping):
        raise ValueError("--spec must contain a JSON object")
    evaluation = gates.evaluate_suite(result, receipts, spec)
    _write_json(args.out, evaluation)
    return EXIT_OK if evaluation["promote"] else EXIT_GATE_BLOCKED


def cmd_blind_make(args: argparse.Namespace) -> int:
    items = _load_json(args.items)
    if not isinstance(items, list):
        raise ValueError("--items must be a JSON list")
    packet, key = blind_review.make_packet(items, seed=args.seed)
    if not args.packet_out or not args.key_out:
        sys.stderr.write(
            "refusing to emit a blind packet without both --packet-out and --key-out; "
            "the key must live separately from the packet\n"
        )
        return EXIT_BLIND
    _write_json(args.packet_out, packet)
    _write_json(args.key_out, key)
    if args.sheet_out:
        Path(args.sheet_out).write_text(blind_review.render_sheet_csv(packet), encoding="utf-8")
    sys.stderr.write(
        f"packet items={len(packet['items'])} seed={packet['seed']}; "
        "distribute only packet media hashes/sheet, keep the key private until scoring completes\n"
    )
    return EXIT_OK


def cmd_blind_score(args: argparse.Namespace) -> int:
    packet = _load_json(args.packet)
    key = _load_json(args.key)
    scores = _load_json(args.scores)
    if not isinstance(scores, list):
        raise ValueError("--scores must be a JSON list")
    try:
        report = blind_review.ingest_scores(
            packet,
            key,
            scores,
            seed=args.seed,
            reveal=bool(args.reveal),
        )
    except blind_review.BlindReviewError as exc:
        sys.stderr.write(f"blind contract violation: {exc}\n")
        return EXIT_BLIND
    _write_json(args.out, report)
    return EXIT_OK


def cmd_deploy_check(args: argparse.Namespace) -> int:
    receipt = _load_json(args.receipt)
    if not isinstance(receipt, Mapping):
        raise ValueError("--receipt must contain a JSON object")
    spec = _load_json(args.spec) if args.spec else None
    if spec is not None and not isinstance(spec, Mapping):
        raise ValueError("--spec must contain a JSON object")
    result = deploy_receipt.check_deploy_receipt(receipt, spec=spec)
    _write_json(args.out, result)
    return EXIT_OK if result["acceptable"] else EXIT_GATE_BLOCKED


def cmd_plan(args: argparse.Namespace) -> int:
    matrix = _load_json(args.matrix)
    if not isinstance(matrix, Mapping):
        raise ValueError("--matrix must contain a JSON object")
    try:
        built = plan.build_plan(
            variants=list(matrix["variants"]),
            cards=list(matrix["cards"]),
            budget=dict(matrix["budget"]),
            estimates=dict(matrix["estimates"]),
            resolutions=list(matrix.get("resolutions", plan.RESOLUTIONS)),
            seconds=[float(value) for value in matrix.get("seconds", plan.SECONDS)],
            concurrency=[int(value) for value in matrix.get("concurrency", plan.CONCURRENCY)],
            warm_states=list(matrix.get("warm_states", plan.WARM_STATES)),
            samples_per_cell=int(matrix.get("samples_per_cell", 5)),
            min_samples_for_p95=int(matrix.get("min_samples_for_p95", 20)),
        )
    except plan.PlanBudgetError as exc:
        sys.stderr.write(f"budget refusal: {exc}\n")
        return EXIT_USAGE
    if args.markdown:
        sys.stdout.write(plan.to_markdown(built))
        if args.out:
            _write_json(args.out, built)
    else:
        _write_json(args.out, built)
    return EXIT_OK


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tests.video_variants.cli",
        description="Offline receipt aggregation, gated comparison and blind A/B review for H3 variants.",
    )
    parser.add_argument("--version", action="version", version="video_variants 1.0.0")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="emit schema-valid synthetic receipts")
    demo.add_argument("--out", default=None)
    demo.set_defaults(func=cmd_demo)

    agg = sub.add_parser("aggregate", help="aggregate receipts into latency/throughput buckets")
    agg.add_argument("--receipts", nargs="+", required=True)
    agg.add_argument("--min-samples", type=int, default=aggregate.DEFAULT_MIN_SAMPLES)
    agg.add_argument("--min-p95-samples", type=int, default=aggregate.DEFAULT_MIN_P95_SAMPLES)
    agg.add_argument("--window-s", type=float, default=None, help="declared campaign window in seconds")
    agg.add_argument("--format", choices=("json", "table"), default="json")
    agg.add_argument("--out", default=None)
    agg.set_defaults(func=cmd_aggregate)

    gate = sub.add_parser("gates", help="evaluate pre-registered gates for a comparison spec")
    gate.add_argument("--receipts", nargs="+", required=True)
    gate.add_argument("--spec", required=True)
    gate.add_argument("--out", default=None)
    gate.set_defaults(func=cmd_gates)

    blind = sub.add_parser("blind", help="randomised blind A/B review over evidence IDs")
    blind_sub = blind.add_subparsers(dest="blind_command", required=True)

    make = blind_sub.add_parser("make", help="create a blind packet + separate key")
    make.add_argument("--items", required=True, help="JSON list of {evidence_id, variant, media_sha256, input_fingerprint}")
    make.add_argument("--seed", type=int, required=True)
    # Not argparse-required: the command itself must explain why both outputs
    # are mandatory (blind key separation) instead of dying with a usage error.
    make.add_argument("--packet-out", default=None)
    make.add_argument("--key-out", default=None)
    make.add_argument("--sheet-out", default=None, help="optional CSV score sheet for reviewers")
    make.set_defaults(func=cmd_blind_make)

    score = blind_sub.add_parser("score", help="ingest a complete score sheet and report")
    score.add_argument("--packet", required=True)
    score.add_argument("--key", required=True)
    score.add_argument("--scores", required=True)
    score.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    score.add_argument("--reveal", action="store_true", help="include token->variant mapping after full coverage")
    score.add_argument("--out", default=None)
    score.set_defaults(func=cmd_blind_score)

    deploy = sub.add_parser(
        "deploy-check",
        help="strict first-local A/V deploy receipt check (declared unsigned; never E2E)",
    )
    deploy.add_argument("--receipt", required=True)
    deploy.add_argument("--spec", default=None, help="optional expected-shape spec to compare against")
    deploy.add_argument("--out", default=None)
    deploy.set_defaults(func=cmd_deploy_check)

    planner = sub.add_parser("plan", help="expand and bound a run matrix (never executes)")
    planner.add_argument("--matrix", required=True)
    planner.add_argument("--markdown", action="store_true")
    planner.add_argument("--out", default=None)
    planner.set_defaults(func=cmd_plan)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        schema.ReceiptError,
        aggregate.AggregateError,
        gates.GateSpecError,
        plan.PlanError,
        deploy_receipt.DeployReceiptError,
    ) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_USAGE
    except (OSError, ValueError, KeyError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())