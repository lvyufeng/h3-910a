"""CLI tests: offline commands, exit codes and blind key separation."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tests.video_variants import blind_review, cli, fixtures, schema

BASELINE = "minimax-h3-original"
TURBO = "minimax-h3-turbo-fl2va-8-v12"


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = cli.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class CliTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name: str, payload) -> str:
        path = self.dir / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)


class DemoAndAggregateTests(CliTestCase):
    def test_demo_emits_schema_valid_receipts(self) -> None:
        out = self.dir / "receipts.json"
        code, _, stderr = run_cli(["demo", "--out", str(out)])
        self.assertEqual(code, cli.EXIT_OK, stderr)
        receipts = json.loads(out.read_text())
        self.assertEqual(len(receipts), len(fixtures.demo_receipts()))
        for receipt in receipts:
            schema.validate_receipt(receipt)

    def test_aggregate_table_reports_buckets(self) -> None:
        out = self.dir / "receipts.json"
        run_cli(["demo", "--out", str(out)])
        code, stdout, stderr = run_cli(["aggregate", "--receipts", str(out), "--format", "table"])
        self.assertEqual(code, cli.EXIT_OK, stderr)
        self.assertIn("q/card-h", stdout)
        self.assertIn("synthetic", stdout)
        self.assertIn(TURBO, stdout)

    def test_aggregate_json_gate_blocks_serialized_concurrency(self) -> None:
        out = self.dir / "receipts.json"
        run_cli(["demo", "--out", str(out)])
        json_out = self.dir / "aggregate.json"
        code, _, _ = run_cli(["aggregate", "--receipts", str(out), "--out", str(json_out)])
        self.assertEqual(code, cli.EXIT_OK)
        result = json.loads(json_out.read_text())
        blocked = {row["description"]["variant"] for row in result["blocked_buckets"]}
        self.assertIn("minimax-h3-pika-fl2va-6", blocked)

    def test_invalid_receipt_exits_usage_error(self) -> None:
        receipt = fixtures.make_receipt(evidence_id="ev-1", request_id="req-1", variant=BASELINE)
        receipt["timing"]["wall_s"] = 1.0
        path = self.write("bad.json", receipt)
        code, _, stderr = run_cli(["aggregate", "--receipts", path])
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("inconsistent with timestamps", stderr)


class GateTests(CliTestCase):
    def build_quality_items(self, count: int = 20) -> list[dict]:
        return [{"vbench_total": {"baseline": 70.0, "candidate": 69.7}} for _ in range(count)]

    def live_receipt_payload(self) -> list[dict]:
        """Contract-stub live receipts: complete provenance chain, stub hashes."""
        payload = []
        for variant, kind, service, steps in (
            (BASELINE, "baseline", 180.0, 49),
            (TURBO, "distilled_lora", 45.0, 8),
        ):
            for index in range(5):
                payload.append(
                    fixtures.contract_live_receipt(
                        evidence_id=f"ev-live-{variant[-3:]}-{index}",
                        request_id=f"req-live-{variant[-3:]}-{index}",
                        variant=variant,
                        variant_kind=kind,
                        submitted_offset_s=1000.0 * index,
                        service_s=service,
                        steps=steps,
                    )
                )
        return payload

    def test_synthetic_fixtures_cannot_pass(self) -> None:
        receipts = self.write("receipts.json", fixtures.demo_receipts())
        spec = self.write(
            "spec.json",
            {
                "baseline_variant": BASELINE,
                "candidates": [TURBO],
                "cells": [{"resolution": "768p", "requested_seconds": 5, "concurrency": 1,
                           "warm_state": "warm_ref_hit"}],
                "throughput": {"min_qualified_per_card_hour": 0.0},
            },
        )
        out = self.dir / "gates.json"
        code, _, _ = run_cli(["gates", "--receipts", receipts, "--spec", spec, "--out", str(out)])
        self.assertEqual(code, cli.EXIT_GATE_BLOCKED)
        result = json.loads(out.read_text())
        self.assertFalse(result["promote"])
        self.assertEqual(result["results"][0]["verdict"], "INELIGIBLE")
        self.assertEqual(result["provenance"]["evidence_classes"], ["synthetic"])

    def test_gates_pass_and_exit_zero(self) -> None:
        receipts = self.write("receipts.json", self.live_receipt_payload())
        spec = self.write(
            "spec.json",
            {
                "baseline_variant": BASELINE,
                "candidates": [TURBO],
                "cells": [{"resolution": "768p", "requested_seconds": 5, "concurrency": 1}],
                "throughput": {"min_qualified_per_card_hour": 0.0},
                "speedup": {"metric": "latency_s.p50", "min_speedup": 2.0},
                "quality": {
                    "metric": "vbench_total",
                    "direction": "higher_better",
                    "tolerance": 1.0,
                    "min_items": 20,
                    "items": self.build_quality_items(),
                },
            },
        )
        out = self.dir / "gates.json"
        code, _, stderr = run_cli(["gates", "--receipts", receipts, "--spec", spec, "--out", str(out)])
        self.assertEqual(code, cli.EXIT_OK, stderr)
        self.assertTrue(json.loads(out.read_text())["promote"])

    def test_gates_block_promotion_with_exit_three(self) -> None:
        receipts = self.write("receipts.json", fixtures.demo_receipts())
        spec = self.write(
            "spec.json",
            {
                "baseline_variant": BASELINE,
                "candidates": [TURBO],
                "cells": [{"resolution": "768p", "requested_seconds": 5, "concurrency": 1}],
                "throughput": {"min_qualified_per_card_hour": 1e9},
                "speedup": {"metric": "latency_s.p50", "min_speedup": 100.0},
            },
        )
        code, _, _ = run_cli(["gates", "--receipts", receipts, "--spec", spec])
        self.assertEqual(code, cli.EXIT_GATE_BLOCKED)


class BlindCliTests(CliTestCase):
    def test_make_requires_both_packet_and_key_outputs(self) -> None:
        items = self.write("items.json", fixtures.demo_quality_items())
        code, _, stderr = run_cli(
            ["blind", "make", "--items", items, "--seed", "3", "--packet-out", str(self.dir / "p.json")]
        )
        self.assertEqual(code, cli.EXIT_BLIND)
        self.assertIn("key must live separately", stderr)

    def test_make_then_score_full_cycle(self) -> None:
        items_path = self.write("items.json", fixtures.demo_quality_items())
        packet_path = self.dir / "packet.json"
        key_path = self.dir / "key.json"
        sheet_path = self.dir / "sheet.csv"
        code, _, stderr = run_cli(
            [
                "blind",
                "make",
                "--items",
                items_path,
                "--seed",
                "13",
                "--packet-out",
                str(packet_path),
                "--key-out",
                str(key_path),
                "--sheet-out",
                str(sheet_path),
            ]
        )
        self.assertEqual(code, cli.EXIT_OK, stderr)
        packet = json.loads(packet_path.read_text())
        key = json.loads(key_path.read_text())
        self.assertNotIn(TURBO, json.dumps(packet))
        self.assertIn("token_A", sheet_path.read_text())

        rows = []
        for item in packet["items"]:
            mapping = key["items"][item["item_id"]]
            candidate_arm = next(arm for arm in ("A", "B") if mapping[arm]["variant"] == TURBO)
            rows.append(
                {
                    "item_id": item["item_id"],
                    "preference": candidate_arm,
                    "rating_A": 4,
                    "rating_B": 3,
                    "reviewer": "r1",
                }
            )
        scores_path = self.write("scores.json", rows)
        report_path = self.dir / "report.json"
        code, _, stderr = run_cli(
            [
                "blind",
                "score",
                "--packet",
                str(packet_path),
                "--key",
                str(key_path),
                "--scores",
                scores_path,
                "--out",
                str(report_path),
            ]
        )
        self.assertEqual(code, cli.EXIT_OK, stderr)
        report = json.loads(report_path.read_text())
        self.assertIsNone(report["reveal"])
        self.assertAlmostEqual(report["candidate_win_rate_decided"], 1.0)

    def test_incomplete_scores_exit_blind_error(self) -> None:
        items_path = self.write("items.json", fixtures.demo_quality_items())
        packet = blind_review.make_packet(fixtures.demo_quality_items(), seed=2)[0]
        packet_path = self.write("packet.json", packet)
        key = blind_review.make_packet(fixtures.demo_quality_items(), seed=2)[1]
        key_path = self.write("key.json", key)
        rows = [
            {"item_id": item["item_id"], "preference": "A", "rating_A": 4, "rating_B": 3, "reviewer": "r1"}
            for item in packet["items"][:-1]
        ]
        scores_path = self.write("scores.json", rows)
        code, _, stderr = run_cli(
            ["blind", "score", "--packet", packet_path, "--key", key_path, "--scores", scores_path]
        )
        self.assertEqual(code, cli.EXIT_BLIND)
        self.assertIn("refusing to report", stderr)


class PlanCliTests(CliTestCase):
    def matrix(self, **budget_overrides) -> dict:
        budget = {"max_runs": 500, "max_card_hours": 100.0, "max_wall_hours": 60.0}
        budget.update(budget_overrides)
        return {
            "variants": [BASELINE, TURBO],
            "cards": ["910A"],
            "budget": budget,
            "estimates": {
                "card_count": 8,
                "per_request_s": {"480p": {"5": 20.0, "10": 35.0}, "768p": {"5": 60.0, "10": 110.0}},
                "concurrency_efficiency": {"1": 1.0, "2": 1.7, "4": 2.8},
            },
            "warm_states": ["warm_uncached", "warm_ref_hit"],
            "samples_per_cell": 5,
        }

    def test_plan_markdown_exit_zero(self) -> None:
        path = self.write("matrix.json", self.matrix())
        code, stdout, stderr = run_cli(["plan", "--matrix", path, "--markdown"])
        self.assertEqual(code, cli.EXIT_OK, stderr)
        self.assertIn("executes: **False**", stdout)

    def test_plan_budget_refusal_exits_usage(self) -> None:
        path = self.write("matrix.json", self.matrix(max_runs=5))
        code, _, stderr = run_cli(["plan", "--matrix", path])
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("budget refusal", stderr)


class ExampleMatrixTests(CliTestCase):
    def example_path(self) -> Path:
        return Path(__file__).resolve().parent / "examples" / "matrix.json"

    def test_example_carries_no_fabricated_measurements(self) -> None:
        matrix = json.loads(self.example_path().read_text(encoding="utf-8"))
        self.assertTrue(self.example_path().exists())
        for resolution, anchors in matrix["estimates"]["per_request_s"].items():
            for seconds, value in anchors.items():
                self.assertIsNone(value, f"{resolution}/{seconds} should be null in the example")
        self.assertIsNone(matrix["estimates"]["concurrency_efficiency"]["2"])
        self.assertIsNone(matrix["estimates"]["concurrency_efficiency"]["4"])
        self.assertIn("NO measurements", " ".join(matrix["_instructions"]))
        self.assertNotIn("cached", matrix["warm_states"])

    def test_planner_refuses_example_until_anchors_are_measured(self) -> None:
        code, _, stderr = run_cli(["plan", "--matrix", str(self.example_path())])
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("missing per_request_s estimate", stderr)


class NoNetworkTests(unittest.TestCase):
    def test_package_never_imports_network_or_numpy_or_torch(self) -> None:
        package_dir = Path(__file__).resolve().parent
        forbidden = (
            "import socket",
            "import requests",
            "import urllib",
            "import http.client",
            "import numpy",
            "import torch",
            "import subprocess",
        )
        # Only the library modules: this test file necessarily names the forbidden
        # imports in its own list.
        modules = [path for path in package_dir.glob("*.py") if not path.name.startswith("test_")]
        self.assertGreaterEqual(len(modules), 6)
        for source in modules:
            text = source.read_text(encoding="utf-8")
            for needle in forbidden:
                self.assertNotIn(needle, text, f"{source.name} must stay offline and dependency-free")


if __name__ == "__main__":
    unittest.main()